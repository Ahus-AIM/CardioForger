"""Acquisition/effect parity and derivatives; analytic fixtures are not scanner calibration."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_imaging_mr import make_protocol

from cardioforger.imaging.mr import coils, kspace, offres, pc, slice
from cardioforger.imaging.mr.effects import ExcitationModel, MRExcitation
from cardioforger.imaging.mr.protocol import MRCoils, MROffResonance
from cardioforger.imaging.mr.susceptibility import dipole_field_hz as reference_dipole
from cardioforger.imaging.mr.tensor_acquisition import (
    AcquisitionPlan,
    acquire,
    assemble,
    combine_rss,
    fixed_noise,
    grid_coordinates,
    sample_points,
    sample_slab,
    validate_clock_coverage,
)
from cardioforger.imaging.mr.tensor_acquisition_effects import (
    chemical_shift_hz,
    coil_sensitivities,
    dipole_field_hz,
    excitation_flip_deg,
    prescribed_field_hz,
    susceptibility_volume,
)
from cardioforger.imaging.volume import VoxelGrid


def _random(shape, seed=1, dtype=torch.float32):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def _finite_difference(function, value, direction, step=1e-5, rtol=1e-5, atol=1e-7):
    x = value.detach().clone().requires_grad_()
    result = function(x)
    derivative = (torch.autograd.grad(result, x)[0].conj() * direction).sum().real
    finite = (function(value + step * direction) - function(value - step * direction)) / (2 * step)
    assert derivative.abs() > 1e-9
    torch.testing.assert_close(derivative, finite.to(derivative.dtype), rtol=rtol, atol=atol)


@pytest.mark.parametrize("complex_values", [False, True])
def test_slab_sampling_independent_original_parity_and_input_immutability(complex_values):
    proto = make_protocol()
    grid = VoxelGrid((-0.04, -0.04, -0.04), 0.005, (16, 16, 16))
    volume = _random(grid.shape)
    if complex_values:
        volume = torch.complex(volume, _random(grid.shape, 2))
    before = volume.clone()
    points = slice.slab_points(grid, proto.plane, proto, "cpu")
    coords = grid_coordinates(points, grid.origin_m, grid.spacing_m, grid.shape, grid.rotation)
    result = sample_slab(volume, coords)
    if complex_values:
        expected = torch.complex(
            slice.sample_slab(volume.real, grid, proto.plane, proto, "cpu"),
            slice.sample_slab(volume.imag, grid, proto.plane, proto, "cpu"),
        )
    else:
        expected = slice.sample_slab(volume, grid, proto.plane, proto, "cpu")
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(volume, before, rtol=0, atol=0)
    torch.testing.assert_close(
        sample_slab(torch.stack((volume, volume * 2)), coords)[1], result * 2
    )


def test_real_complex_coordinate_volume_and_pose_gradients():
    volume = torch.complex(
        _random((5, 6, 7), dtype=torch.float64), _random((5, 6, 7), 2, torch.float64)
    )
    coordinates = _random((2, 3, 4, 3), dtype=torch.float64) * 0.2 + 0.071
    weight = _random((3, 4), 3, torch.float64)
    _finite_difference(
        lambda x: (sample_slab(volume, x).real * weight).sum(),
        coordinates,
        _random(coordinates.shape, 8, torch.float64),
        step=1e-6,
    )
    _finite_difference(
        lambda x: (sample_slab(x, coordinates).imag * weight).sum(),
        volume,
        torch.complex(
            _random(volume.shape, 3, torch.float64), _random(volume.shape, 4, torch.float64)
        ),
    )
    centre = torch.tensor([0.01, 0.02, 0.03], dtype=torch.float64)
    relative = _random((2, 3, 4, 3), 10, torch.float64) * 0.001
    _finite_difference(
        lambda x: (
            sample_slab(volume, grid_coordinates(relative + x, (0, 0, 0), 0.01, volume.shape))
            .real.square()
            .sum()
        ),
        centre,
        torch.tensor([0.2, -0.1, 0.3], dtype=torch.float64),
        step=1e-7,
    )


def test_grid_coordinate_rotation_spacing_and_origin_derivatives():
    point = torch.tensor([[0.021, 0.032, 0.043]], dtype=torch.float64)
    parameters = torch.tensor([0.003, 0.01, 0.2], dtype=torch.float64)

    def loss(x):
        c, s = x[2].cos(), x[2].sin()
        z = x[2] * 0
        rotation = torch.stack((c, -s, z, s, c, z, z, z, z + 1)).reshape(3, 3)
        return grid_coordinates(point, x[0].expand(3), x[1], (8, 9, 10), rotation).square().sum()

    _finite_difference(
        loss, parameters, torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64), step=1e-7
    )


def _reference_finish(images, frame_index, sens, noise_sigma, seed, keep, venc):
    proto = SimpleNamespace(matrix=images.shape[-2:])
    output = torch.stack(
        [
            torch.stack([kspace.assemble(images[e] * s, frame_index, proto) for s in sens])
            for e in range(images.shape[0])
        ]
    )
    output = kspace.add_noise(output, noise_sigma, seed)
    if keep is not None:
        by_row = np.empty(len(keep), dtype=bool)
        by_row[kspace.line_rows(len(keep))] = keep
        output = output * torch.as_tensor(by_row)[:, None]
    reconstructed = torch.fft.ifft2(output, norm="ortho")
    if sens.shape[0] == 1:
        combined = reconstructed[:, 0]
    elif venc is None:
        combined = torch.stack([coils.combine_rss(im) for im in reconstructed])
    else:
        combined = torch.stack([coils.combine_roemer(im, sens) for im in reconstructed])
    phase, velocity = (
        (None, None) if venc is None else pc.velocity_map(combined[1], combined[0], venc)
    )
    return output, combined, phase, velocity


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("phase_contrast", [False, True])
@pytest.mark.parametrize("accelerated", [False, True])
def test_acquisition_matches_production_noise_coils_pc_and_line_order(
    channels, phase_contrast, accelerated
):
    encodings, ny, nx = (2 if phase_contrast else 1), 7, 9
    images = torch.complex(_random((encodings, 4, ny, nx)), _random((encodings, 4, ny, nx), 2))
    index = torch.tensor([[0, 1, 2, 3, 2, 1, 0], [3, 3, 1, 1, 2, 0, 0]])
    sens = torch.complex(_random((channels, ny, nx), 3), _random((channels, ny, nx), 4))
    keep = torch.arange(ny) % 2 == 0 if accelerated else None
    venc = 0.8 if phase_contrast else None
    noise = fixed_noise((encodings, channels, 2, ny, nx), seed=13)
    result = acquire(
        images, index, sensitivities=sens, noise=noise, sigma=0.021, keep_lines=keep, venc_m_s=venc
    )
    expected, combined, phase, velocity = _reference_finish(
        images, index.numpy(), sens, 0.021, 13, keep, venc
    )
    torch.testing.assert_close(result.kspace, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(result.combined, combined, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(result.cine, combined[0].abs(), rtol=1e-6, atol=1e-6)
    if phase_contrast:
        torch.testing.assert_close(result.phase_difference_rad, phase, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(result.velocity_m_s, velocity, rtol=1e-6, atol=1e-6)


def test_acquisition_joint_complex_gradients_and_sigma_zero():
    # Smooth positive phantom avoids phase wraps and zero RSS singularities.
    coordinates = _random((1, 3, 4, 3), 1, torch.float64) * 0.1 + 0.07
    volume = _random((4, 4, 4), 2, torch.float64) * 0.01 + 1
    index = torch.tensor([[0, 0, 0]])
    noise = fixed_noise((2, 2, 1, 3, 4), seed=5, dtype=torch.float64)
    controls = torch.tensor([0.01, 0.12, 0.0, 0.9, 1.2], dtype=torch.float64)

    def loss(x):
        slab = sample_slab(volume, coordinates + x[0])
        reference = slab.to(torch.complex128)
        image = torch.stack((reference, reference * torch.exp(1j * x[1])))[:, None]
        sens = torch.stack((torch.ones_like(slab), 0.8 + slab * x[3])).to(torch.complex128)
        result = acquire(image, index, sensitivities=sens, noise=noise, sigma=x[2], venc_m_s=x[4])
        return (
            result.kspace.real.square().sum() * 0.1
            + result.cine.square().sum()
            + result.velocity_m_s.square().sum()
        )

    value = controls.requires_grad_()
    grads = torch.autograd.grad(loss(value), value)[0]
    assert torch.isfinite(grads).all() and (grads.abs() > 1e-7).all()
    for i in range(len(controls)):
        _finite_difference(
            loss, controls, torch.eye(len(controls), dtype=torch.float64)[i], step=1e-6
        )


def test_particle_line_mapping_sums_exactly_and_gradients():
    images = _random((1, 3, 4, 5)).requires_grad_()
    particle = _random((1, 5, 4, 5), 2).requires_grad_()
    mapping = torch.tensor([[0, 1, 2, 0]])
    particle_mapping = torch.tensor([[4, 3, 2, 1]])
    result = acquire(
        images, mapping, particle_images=particle, particle_frame_index=particle_mapping
    )
    expected = assemble(images, mapping) + assemble(particle, particle_mapping)
    torch.testing.assert_close(result.kspace[:, 0], expected, rtol=0, atol=0)
    gradients = torch.autograd.grad(result.kspace.abs().square().sum(), (images, particle))
    assert all(torch.isfinite(g).all() and g.abs().max() > 0 for g in gradients)


def test_plan_fresh_graph_geometry_changes_repeated_backward_and_invalidation():
    mapping = torch.tensor([[0, 1, 0, 1]])
    plan = AcquisitionPlan(mapping, frames=2, matrix=(4, 5), seed=2)
    mapping.zero_()  # caller's topology is copied, not aliased
    for scale in (1.0, 1.3):
        images = (_random((1, 2, 4, 5)) * scale).requires_grad_()
        first = plan(images, sigma=torch.tensor(0.02))
        second = plan(images, sigma=torch.tensor(0.02))
        torch.testing.assert_close(first.kspace, second.kspace, rtol=0, atol=0)
        first.cine.square().sum().backward()
        assert torch.isfinite(images.grad).all()
    plan.noise.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        plan(_random((1, 2, 4, 5)))


def test_plan_rejects_changed_topology_and_missing_history():
    with pytest.raises(ValueError, match="missing frames"):
        AcquisitionPlan([[0, 1, -1]], frames=2, matrix=(3, 4))
    plan = AcquisitionPlan([[0, 1, 0]], frames=2, matrix=(3, 4))
    with pytest.raises(ValueError, match="topology"):
        plan(torch.ones((1, 3, 3, 4)))
    with pytest.raises(ValueError, match="coil count"):
        plan(torch.ones((1, 2, 3, 4)), sensitivities=torch.ones((2, 3, 4)))
    with pytest.raises(ValueError, match="cover"):
        validate_clock_coverage([0, 0.1], [0.02, 0.1], readout_duration_s=0.002)
    with pytest.raises(ValueError, match="increasing"):
        validate_clock_coverage([0, 0.1, 0.1], [0.02])
    assert validate_clock_coverage([0, 0.1], [0.02, 0.08], preparation_start_s=0.01) == (0.01, 0.08)
    proto = make_protocol(phase_duration_s=0.048, acquisition={"readout_duration_ms": 1})
    plan = AcquisitionPlan.from_protocol(proto, np.linspace(0, 0.096, 49))
    expected, _ = kspace.map_lines_to_frames(proto, np.linspace(0, 0.096, 49))
    np.testing.assert_array_equal(plan.frame_index, expected)
    with pytest.raises(ValueError, match="cover"):
        AcquisitionPlan.from_protocol(proto, np.linspace(0, 0.09, 46))


@pytest.mark.parametrize("geometry", ["uniform", "gaussian", "loop"])
def test_receive_sensitivities_nondefault_production_parity(geometry):
    proto = make_protocol(matrix=[6, 7], views_per_segment=6)
    spec = MRCoils(
        count=1 if geometry == "uniform" else 3,
        geometry=geometry,
        ring_start_deg=27,
        ring_radius_m=None if geometry == "uniform" else 0.09,
        sigma_m=0.052 if geometry == "gaussian" else None,
        loop_radius_m=0.031 if geometry == "loop" else None,
    )
    points, _ = coils._pixel_points(proto.plane, proto, "cpu")
    axes = torch.tensor(
        [proto.plane.readout_axis, proto.plane.phase_axis, proto.plane.normal], dtype=torch.float64
    )
    result = coil_sensitivities(
        points,
        proto.plane.center_m,
        axes,
        count=spec.count,
        geometry=geometry,
        ring_radius_m=0.09,
        ring_start_deg=27,
        sigma_m=0.052,
        loop_radius_m=0.031,
    )
    torch.testing.assert_close(
        result, coils.sensitivities(spec, proto.plane, proto, "cpu"), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("geometry", ["gaussian", "loop"])
def test_receive_sensitivity_pose_radius_polarization_gradients(geometry):
    proto = make_protocol(matrix=[4, 5], views_per_segment=4)
    points, _ = coils._pixel_points(proto.plane, proto, "cpu")
    controls = torch.tensor([0.09, 0.052, 0.031, 0.003, 0.2, 22.0], dtype=torch.float64)
    weight = torch.arange(20, dtype=torch.float64).reshape(4, 5) / 20

    def loss(x):
        sens = coil_sensitivities(
            points + x[3],
            (0, 0, 0),
            torch.eye(3, dtype=torch.float64),
            count=3,
            geometry=geometry,
            ring_radius_m=x[0],
            sigma_m=x[1],
            loop_radius_m=x[2],
            ring_start_deg=x[5],
            b0_axis=torch.stack((x[4], x[4] * 0, x[4] * 0 + 1)),
            dtype=torch.complex128,
        )
        return (sens.real.square() * weight).sum() + sens.imag.square().sum() * 0.2

    for i in [0, 1, 3, 5] if geometry == "gaussian" else [0, 2, 3, 4, 5]:
        _finite_difference(
            loss, controls, torch.eye(len(controls), dtype=torch.float64)[i], step=1e-7, rtol=1e-4
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_loop_coil_checkpoint_preserves_values_and_adjoint():
    from cardioforger.imaging.mr.tensor_acquisition_effects import (
        _coil_quadrature,
        _loop_field,
    )

    device = torch.device("cuda")
    random = torch.Generator(device=device).manual_seed(1041)
    values = tuple(
        torch.randn(shape, dtype=torch.float64, device=device, generator=random).mul_(0.03)
        for shape in ((4171, 3), (8, 96, 3), (8, 96, 3))
    )
    values[0][0].copy_(values[1][0, 0])
    for value in values:
        value.requires_grad_()

    saved_sizes = []

    def pack(value):
        saved_sizes.append(value.nbytes)
        return value.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        actual = _loop_field(*values)
    assert 0 < sum(saved_sizes) < (1 << 20)
    expected = _coil_quadrature(*values)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    gradient = torch.randn(actual.shape, dtype=actual.dtype, device=device, generator=random)
    actual_vjp = torch.autograd.grad(actual, values, gradient)
    expected_vjp = torch.autograd.grad(expected, values, gradient)
    torch.testing.assert_close(actual_vjp, expected_vjp, rtol=1e-10, atol=1e-7)


def test_prescribed_field_excitation_nondefault_parity():
    proto = make_protocol()
    points = _random((3, 4, 3), dtype=torch.float64) * 0.002
    plane = proto.plane
    axes = torch.tensor([plane.readout_axis, plane.phase_axis, plane.normal], dtype=torch.float64)
    off = MROffResonance(
        offset_hz=22, linear_hz_per_m=(12, -23, 34), quadratic_hz_per_m2=(200, -300, 400)
    )
    expected = offres.FieldModel(off, plane, "cpu")(points)
    result = prescribed_field_hz(
        points,
        plane.center_m,
        axes,
        offset_hz=22,
        linear_hz_per_m=off.linear_hz_per_m,
        quadratic_hz_per_m2=off.quadratic_hz_per_m2,
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    spec = MRExcitation(b1_scale=0.9, linear_per_m=(2, -3, 4), slice_profile="cosine")
    expected = ExcitationModel(spec, plane, proto.slice_thickness_m, 61, "cpu")(points)
    result = excitation_flip_deg(
        points,
        plane.center_m,
        axes,
        proto.slice_thickness_m,
        61,
        b1_scale=0.9,
        linear_per_m=spec.linear_per_m,
        slice_profile="cosine",
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_prescribed_map_field_and_excitation_all_continuous_gradients():
    points = torch.tensor([[0.011, 0.012, 0.013], [0.013, 0.015, 0.016]], dtype=torch.float64)
    field_map = _random((4, 4, 4), dtype=torch.float64)
    controls = torch.tensor([2.0, 0.9, 0.05, 61.0, 0.001, 0.02], dtype=torch.float64)

    def loss(x):
        moved = points + x[4]
        field = prescribed_field_hz(
            moved,
            torch.zeros(3),
            torch.eye(3),
            offset_hz=x[0],
            linear_hz_per_m=torch.stack((x[0], x[0] * 2, -x[0])),
            field_map=field_map * x[5],
            map_origin_m=(0.005, 0.005, 0.005),
            map_spacing_m=0.01,
        )
        flip = excitation_flip_deg(
            moved, torch.zeros(3), torch.eye(3), x[2], x[3], b1_scale=x[1], slice_profile="cosine"
        )
        return field.square().sum() + flip.square().sum()

    for i in range(len(controls)):
        _finite_difference(
            loss, controls, torch.eye(len(controls), dtype=torch.float64)[i], step=1e-7, rtol=1e-4
        )
    map_coords = grid_coordinates(points, (0, 0, 0), 0.01, field_map.shape)
    _finite_difference(
        lambda x: sample_points(x, map_coords).square().sum(),
        field_map,
        _random(field_map.shape, 3, torch.float64),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dipole_production_parity_and_material_axis_field_gradients(dtype):
    chi = _random((5, 6, 7), dtype=dtype)
    axis = torch.tensor([0.2, 0.1, 1.0], dtype=dtype)
    result = dipole_field_hz(chi, 0.002, 1.5, axis)
    expected = reference_dipole(chi, 0.002, 1.5, axis)
    error = result - expected
    assert error.abs().max() / expected.abs().max() <= 1e-6
    assert error.square().mean().sqrt() / expected.square().mean().sqrt() <= 1e-6
    if dtype == torch.float64:
        _finite_difference(
            lambda x: dipole_field_hz(x, 0.002, 1.5, axis).square().mean(),
            chi,
            _random(chi.shape, 3, dtype),
            step=1e-6,
            rtol=1e-5,
        )
        _finite_difference(
            lambda x: dipole_field_hz(chi, 0.002, x, axis).square().mean(),
            torch.tensor(1.5, dtype=dtype),
            torch.tensor(1.0, dtype=dtype),
        )
        _finite_difference(
            lambda x: dipole_field_hz(chi, 0.002, 1.5, x).square().mean(),
            axis,
            torch.tensor([0.1, 0.2, 0.3], dtype=dtype),
        )


def test_susceptibility_coarsening_and_chemical_shift_gradient():
    chi = _random((5, 6, 7), dtype=torch.float64).requires_grad_()
    result = susceptibility_volume(chi, 0.002, 1.5, (0, 0, 1))
    pooled = torch.nn.functional.avg_pool3d(
        torch.nn.functional.pad(chi[None, None], (0, 1, 0, 0, 0, 1)), 2, 2
    )[0, 0]
    expected = reference_dipole(pooled, 0.004, 1.5)
    torch.testing.assert_close(result, expected, rtol=1e-6, atol=1e-6)
    result.square().sum().backward()
    assert torch.isfinite(chi.grad).all() and chi.grad.abs().sum() > 0
    _finite_difference(
        lambda x: chemical_shift_hz(x, 1.5).square().sum(),
        torch.tensor([-3.4, 0.2], dtype=torch.float64),
        torch.tensor([0.1, 0.2], dtype=torch.float64),
    )


def test_sampler_zero_outside_and_static_plan_replacement_rejected():
    volume = torch.ones((4, 4, 4), dtype=torch.float64, requires_grad=True)
    coords = torch.full((2, 3, 4, 3), 4.0, dtype=torch.float64, requires_grad=True)
    image = sample_slab(volume, coords)
    assert torch.equal(image, torch.zeros_like(image))
    grads = torch.autograd.grad(image.sum(), (volume, coords))
    assert all(torch.equal(g, torch.zeros_like(g)) for g in grads)
    plan = AcquisitionPlan([[0, 0, 0]], frames=1, matrix=(3, 4))
    plan.frame_index = plan.frame_index.clone()
    with pytest.raises(RuntimeError, match="replaced"):
        plan(torch.ones((1, 1, 3, 4)))
    with pytest.raises(ValueError, match="integer"):
        AcquisitionPlan([[0.0, 0.5, 0.0]], frames=1, matrix=(3, 4))
    with pytest.raises(ValueError, match="finite"):
        validate_clock_coverage([0, 1], [0.2], readout_duration_s=float("nan"))


def test_mutating_coil_fields_under_existing_backward_fails():
    images = torch.ones((1, 1, 3, 4), dtype=torch.float64, requires_grad=True)
    sens = torch.ones((2, 3, 4), dtype=torch.float64, requires_grad=True)
    result = acquire(images, torch.tensor([[0, 0, 0]]), sensitivities=sens)
    with torch.no_grad():
        sens.add_(0.1)
    with pytest.raises(RuntimeError, match="modified by an inplace"):
        result.cine.sum().backward()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_cuda_current_stream_reuse_parity_and_fresh_geometry_gradients():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device("cuda:0")
    producer, consumer = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    with torch.cuda.stream(producer):
        plan = AcquisitionPlan(
            torch.tensor([[0, 1, 0, 1]], device=device), frames=2, matrix=(4, 5), channels=2, seed=3
        )
    for step in (0.0, 0.02):
        with torch.cuda.stream(consumer):
            shift = torch.tensor(step, device=device, dtype=torch.float64, requires_grad=True)
            volume = torch.arange(216, device=device, dtype=torch.float64).reshape(6, 6, 6) / 216
            coords = (
                torch.linspace(-0.4, 0.4, 120, device=device, dtype=torch.float64).reshape(
                    2, 4, 5, 3
                )
                + shift
            )
            sampled = sample_slab(volume, coords)
            images = torch.stack((sampled, sampled * 1.1))[None]
            sens = torch.stack((torch.ones_like(sampled), sampled * 0.2 + 0.8)).to(torch.complex128)
            result = plan(images, sensitivities=sens, sigma=0.01)
            loss = result.kspace.abs().square().sum() + result.cine.square().sum()
            derivative = torch.autograd.grad(loss, shift)[0]
            expected = acquire(
                images, plan.frame_index, sensitivities=sens, noise=plan.noise, sigma=0.01
            )
        consumer.synchronize()
        torch.testing.assert_close(result.kspace, expected.kspace, rtol=0, atol=0)
        assert torch.isfinite(derivative) and derivative.abs() > 0
        reference_slab = sample_slab(volume.cpu(), coords.detach().cpu())
        torch.testing.assert_close(sampled.cpu(), reference_slab, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("effects", [False, True])
def test_prepared_adapter_plain_and_full_effects_matches_production(effects):
    from test_imaging_mr import BOUNDS, phantom

    from cardioforger.imaging.mr.tensor_acquisition_adapter import (
        PreparedRasterAcquisition,
    )
    from cardioforger.imaging.renderers import MRRenderer

    changes = {"noise_relative": 0.01}
    if effects:
        changes.update(
            off_resonance={
                "offset_hz": 17,
                "linear_hz_per_m": [12, -20, 34],
                "quadratic_hz_per_m2": [40, 0, 20],
            },
            chemical_shift={"enabled": True},
            susceptibility={
                "role_ppm": {"myocardium": 0.4},
                "coarse_factor": 2,
                "padding_factor": 2,
            },
            excitation={
                "b1_scale": 0.9,
                "linear_per_m": [0.3, -0.2, 0.1],
                "slice_profile": "cosine",
            },
            coils={
                "count": 3,
                "geometry": "gaussian",
                "ring_radius_m": 0.09,
                "sigma_m": 0.05,
                "acceleration": 2,
                "acs_lines": 4,
            },
        )
    proto = make_protocol(**changes)
    mesh, materials, frames = phantom([0.0001 * i for i in range(9)], "cpu")
    renderer = MRRenderer(0.005, BOUNDS, seed=3)
    prepared = renderer.prepare(mesh, materials, proto, "cpu")
    job = renderer.start(prepared, frames)
    adapter = PreparedRasterAcquisition(job)
    actual = adapter(adapter.materials())
    if effects:
        with pytest.warns(UserWarning, match="zero-filling"):
            reference = renderer.render(prepared, frames)
    else:
        reference = renderer.render(prepared, frames)
    expected = torch.as_tensor(reference.kspace)
    values = actual.kspace[0] if effects else actual.kspace[0, 0]
    difference = values - expected
    assert difference.abs().max() / expected.abs().max() <= 1e-6
    assert difference.abs().square().mean().sqrt() / expected.abs().square().mean().sqrt() <= 1e-6
    expected_cine = torch.as_tensor(reference.cine)
    assert (actual.cine - expected_cine).abs().max() / expected_cine.max() <= 1e-6


@pytest.mark.parametrize("voxel_effects", [False, True])
def test_prepared_adapter_pc_flow_coils_matches_production(voxel_effects):
    from test_imaging_mr_extensions import BOUNDS, flow_frames, protocol

    from cardioforger.imaging.mr.tensor_acquisition_adapter import (
        PreparedRasterAcquisition,
    )
    from cardioforger.imaging.mr.tensor_flow import eulerian_flow_factors
    from cardioforger.imaging.renderers import MRRenderer

    proto = protocol(
        sequence="pc",
        pc={"venc_m_s": 0.9, "direction": "through_plane"},
        flow={"t_inflow_s": 0.002, "v_dephase_m_s": 0.4},
        coils={"count": 2, "geometry": "loop", "ring_radius_m": 0.09, "loop_radius_m": 0.04},
        **({"off_resonance": {"offset_hz": 12.0}} if voxel_effects else {}),
    )
    mesh, materials, frames = flow_frames((0.02, 0.03, 0.1), "cpu")
    renderer = MRRenderer(0.008, BOUNDS, seed=7)
    prepared = renderer.prepare(mesh, materials, proto, "cpu")
    adapter = PreparedRasterAcquisition(renderer.start(prepared, frames))
    actual = adapter(adapter.materials(), flow_operator=eulerian_flow_factors)
    reference = renderer.render(prepared, frames)
    expected = torch.as_tensor(reference.kspace)
    error = actual.kspace - expected
    assert error.abs().max() / expected.abs().max() <= 1e-6
    assert error.abs().square().mean().sqrt() / expected.abs().square().mean().sqrt() <= 1e-6
    torch.testing.assert_close(actual.cine, torch.as_tensor(reference.cine), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        actual.velocity_m_s, torch.as_tensor(reference.arrays["velocity_m_s"]), rtol=1e-5, atol=1e-6
    )


def test_prepared_adapter_joint_material_acquisition_pose_fields_and_coil_gradients():
    from test_imaging_mr import BOUNDS, phantom

    from cardioforger.imaging.mr.tensor_acquisition_adapter import (
        PreparedRasterAcquisition,
    )
    from cardioforger.imaging.renderers import MRRenderer

    proto = make_protocol(
        phases=1,
        matrix=[8, 8],
        views_per_segment=8,
        off_resonance={"offset_hz": 17, "linear_hz_per_m": [12, -20, 34]},
        chemical_shift={"enabled": True},
        susceptibility={"role_ppm": {"myocardium": 0.4}},
        excitation={"b1_scale": 0.9, "linear_per_m": [0.3, -0.2, 0.1], "slice_profile": "cosine"},
        coils={"count": 2, "geometry": "gaussian", "ring_radius_m": 0.09, "sigma_m": 0.05},
        noise_relative=0.01,
    )
    mesh, materials, frames = phantom([0.0001 * i for i in range(9)], "cpu")
    renderer = MRRenderer(0.005, BOUNDS, seed=3)
    adapter = PreparedRasterAcquisition(
        renderer.start(renderer.prepare(mesh, materials, proto, "cpu"), frames)
    )
    table, controls = adapter.materials(), adapter.controls()
    myocardium = adapter.role_indices["myocardium"]
    basis = torch.zeros_like(table)
    basis[myocardium, 0] = 0.1
    weight = torch.arange(64, dtype=torch.float32).reshape(1, 1, 1, 8, 8) / 64

    def loss(x):
        c = {
            "tr_ms": controls["tr_ms"] + 0.2 * x[1],
            "te_ms": controls["te_ms"] + 0.1 * x[2],
            "flip_deg": controls["flip_deg"] + 5 * x[3],
            "centre_m": controls["centre_m"] + x[4] * torch.tensor([0.001, -0.0005, 0.0002]),
            "thickness_m": controls["thickness_m"] + 0.001 * x[5],
            "offres_offset_hz": controls["offres_offset_hz"] + 10 * x[6],
            "b1_scale": controls["b1_scale"] + 0.2 * x[7],
            "coil_ring_radius_m": controls["coil_ring_radius_m"] + 0.01 * x[8],
        }
        output = adapter(table + x[0] * basis, controls=c)
        return (
            output.kspace.real.square().sum()
            + (output.kspace.imag * weight).sum() * 0.1
            + output.cine.square().sum()
        )

    parameters = torch.zeros(9, dtype=torch.float64, requires_grad=True)
    gradient = torch.autograd.grad(loss(parameters), parameters)[0]
    assert torch.isfinite(gradient).all() and (gradient.abs() > 1e-7).all()
    # FP32 volume seams match production; finite differences use a resolvable
    # parameter step. High-precision independent helper controls are above.
    for i in range(9):
        _finite_difference(
            loss,
            parameters,
            torch.eye(9, dtype=torch.float64)[i],
            step=0.003,
            rtol=0.001,
            atol=1e-5,
        )
    # A changed material/pose constructs a new graph; reusing preparation is safe.
    for value in (0.0, 0.02):
        fresh = torch.full((9,), value, dtype=torch.float64, requires_grad=True)
        loss(fresh).backward()
        assert torch.isfinite(fresh.grad).all()


def test_prepared_adapter_rejects_source_mutation_absent_effect_and_clock_crossing():
    import dataclasses

    from test_imaging_mr import BOUNDS, phantom

    from cardioforger.imaging.mr.tensor_acquisition_adapter import (
        PreparedRasterAcquisition,
    )
    from cardioforger.imaging.renderers import MRRenderer

    proto = make_protocol()
    mesh, materials, frames = phantom([0.0] * 9, "cpu")
    renderer = MRRenderer(0.01, BOUNDS, seed=3)
    job = renderer.start(renderer.prepare(mesh, materials, proto, "cpu"), frames)
    adapter = PreparedRasterAcquisition(job)
    table = adapter.materials()
    with pytest.raises(ValueError, match="enable_effects"):
        adapter(table, controls={"offres_offset_hz": torch.tensor(1.0)})
    with pytest.raises(ValueError, match="must be tensors"):
        adapter(table, controls={"tr_ms": 3.1})
    with pytest.raises(RuntimeError, match="branch"):
        adapter(table, controls={"start_time_s": torch.tensor(0.01)})
    enabled = PreparedRasterAcquisition(
        job, rasters=adapter.rasters, enable_effects=("prescribed",)
    )
    output = enabled(table, controls={"offres_offset_hz": torch.tensor(20.0, requires_grad=True)})
    assert torch.isfinite(output.cine).all()
    role = materials.properties.roles["myocardium"]
    materials.properties.roles["myocardium"] = dataclasses.replace(
        role, pd_relative=role.pd_relative * 0.9
    )
    with pytest.raises(RuntimeError, match="policy changed"):
        adapter(table)
    materials.properties.roles["myocardium"] = role
    adapter.rasters[0].part_id.add_(0)
    with pytest.raises(RuntimeError, match="raster/texture changed"):
        adapter(table)


@pytest.mark.parametrize("voxel_effects", [False, True])
@pytest.mark.parametrize("overlapping_texture", [False, True])
def test_prepared_adapter_material_texture_parity_and_grouped_gradient(
    voxel_effects, overlapping_texture
):
    import dataclasses

    from test_imaging_mr import BOUNDS, phantom

    from cardioforger.imaging.mr.tensor_acquisition_adapter import (
        PreparedRasterAcquisition,
    )
    from cardioforger.imaging.renderers import MRRenderer
    from cardioforger.imaging.scene.layer import Scene
    from cardioforger.imaging.scene.texture import TextureLayer, TextureSpec

    proto = make_protocol(
        phases=1,
        **(
            {"off_resonance": {"offset_hz": 21}, "excitation": {"b1_scale": 0.9}}
            if voxel_effects
            else {}
        ),
    )
    mesh, materials, frames = phantom([0.0001 * i for i in range(9)], "cpu")
    spec = TextureSpec.from_dict(
        {
            "schema": 1,
            "provenance": "tensor MR material texture unit fixture",
            "seed": 3,
            "roles": {
                "myocardium": [
                    {
                        "kind": "isotropic",
                        "correlation_m": 0.006,
                        "mr_pd": 0.2,
                        "mr_t1": 0.1,
                        "mr_t2": 0.2,
                    }
                ]
            },
        }
    )
    scene = Scene([TextureLayer(spec, mesh, frames[0].positions_m)])
    renderer = MRRenderer(0.005, BOUNDS, seed=3)
    prepared = renderer.prepare(mesh, materials, proto, "cpu", scene=scene)
    job = renderer.start(prepared, frames)
    rasters = None
    if overlapping_texture:
        rasters = []
        for index in job.used:
            raster = job.raster(prepared.cache, int(index))
            tex = raster.texture
            # Earlier overlapping provider differs; later original row owns it.
            duplicate = dataclasses.replace(
                tex,
                index=torch.cat((tex.index[:1], tex.index)),
                part_id=torch.cat((tex.part_id[:1], tex.part_id)),
                fields=torch.cat((tex.fields[:1] + 0.3, tex.fields)),
            )
            rasters.append(dataclasses.replace(raster, texture=duplicate))
    adapter = PreparedRasterAcquisition(job, rasters)
    assert all(value is not None for value in adapter.texture)
    table = adapter.materials().requires_grad_()
    actual = adapter(table)
    expected = renderer.render(prepared, frames)
    error = actual.kspace[0, 0] - expected.kspace
    assert error.abs().max() / expected.kspace.abs().max() <= 1e-6
    assert error.abs().square().mean().sqrt() / expected.kspace.abs().square().mean().sqrt() <= 1e-6
    actual.kspace.abs().square().sum().backward()
    gradient = table.grad[adapter.role_indices["myocardium"], :3]
    assert torch.isfinite(gradient).all() and (gradient.abs() > 0).all()
    scale = torch.tensor([0.8, 0.9, 1.1], dtype=torch.float64, requires_grad=True)

    def texture_score(value):
        return (
            adapter(table.detach(), controls={"texture_scale": value}).cine.double().square().sum()
        )

    derivative = torch.autograd.grad(texture_score(scale), scale)[0]
    assert torch.isfinite(derivative).all() and (derivative.abs() > 0).all()
    for index in range(3):
        direction = torch.eye(3, dtype=torch.float64)[index] * 0.005
        fd = (
            texture_score(scale.detach() + direction) - texture_score(scale.detach() - direction)
        ) / 0.01
        torch.testing.assert_close(derivative[index], fd, rtol=0.03, atol=1e-5)


def test_prepared_adapter_complete_explicit_clock_branch_and_readout_checks():
    from test_imaging_mr import BOUNDS, phantom

    from cardioforger.imaging.mr.tensor_acquisition_adapter import (
        PreparedRasterAcquisition,
    )
    from cardioforger.imaging.renderers import MRRenderer

    proto = make_protocol(
        phases=1,
        matrix=[8, 8],
        views_per_segment=8,
        phase_duration_s=0.024,
        acquisition={"readout_duration_ms": 1.0},
    )
    mesh, materials, frames = phantom([0.0] * 9, "cpu")
    renderer = MRRenderer(0.01, BOUNDS, seed=3)
    job = renderer.start(renderer.prepare(mesh, materials, proto, "cpu"), frames)
    adapter = PreparedRasterAcquisition(job)
    table = adapter.materials()
    tr = torch.tensor(3.01, dtype=torch.float64, requires_grad=True)
    controls = adapter._controls({"tr_ms": tr})
    times = adapter._validate_clock(controls)
    torch.testing.assert_close(
        times[0], (torch.arange(8, dtype=torch.float64) * tr + proto.te_ms) * 1e-3
    )
    torch.testing.assert_close(controls["phase_duration_s"], tr * 0.008)
    result = adapter(table, controls={"tr_ms": tr})
    gradient = torch.autograd.grad(result.cine.square().sum(), tr)[0]
    assert torch.isfinite(gradient) and gradient.abs() > 0
    with pytest.raises(RuntimeError, match="RF timing"):
        adapter(table, controls={"readout_duration_s": torch.tensor(0.004)})
    with pytest.raises(RuntimeError, match="branch"):
        adapter(table, controls={"tr_ms": torch.tensor(3.8)})


def test_prepared_adapter_supplied_velocity_and_flow_controls_have_gradients():
    from test_imaging_mr_extensions import BOUNDS, flow_frames, protocol

    from cardioforger.imaging.mr.tensor_acquisition_adapter import (
        PreparedRasterAcquisition,
    )
    from cardioforger.imaging.mr.tensor_flow import eulerian_flow_factors
    from cardioforger.imaging.renderers import MRRenderer

    proto = protocol(
        sequence="pc",
        pc={"venc_m_s": 0.9, "direction": "through_plane"},
        flow={"t_inflow_s": 0.002, "v_dephase_m_s": 0.4},
    )
    mesh, materials, frames = flow_frames((0.02, 0.03, 0.1), "cpu")
    renderer = MRRenderer(0.008, BOUNDS, seed=7)
    adapter = PreparedRasterAcquisition(
        renderer.start(renderer.prepare(mesh, materials, proto, "cpu"), frames)
    )
    table = adapter.materials()
    defaults = adapter.controls()

    def loss(x):
        controls = {
            "venc_m_s": defaults["venc_m_s"] + x[1] * 0.1,
            "t_inflow_s": defaults["t_inflow_s"] + x[2] * 0.001,
            "v_dephase_m_s": defaults["v_dephase_m_s"] + x[3] * 0.1,
        }
        velocity = [v.double() * (1 + x[0] * 0.1) for v in adapter.velocity]
        result = adapter(
            table, controls=controls, velocity_volumes=velocity, flow_operator=eulerian_flow_factors
        )
        return (
            result.kspace.real.square().sum()
            + result.cine.square().sum()
            + result.velocity_m_s.square().sum() * 0.1
        )

    value = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    gradients = torch.autograd.grad(loss(value), value)[0]
    assert torch.isfinite(gradients).all() and (gradients.abs() > 1e-8).all()
    for index in range(4):
        _finite_difference(
            loss, value, torch.eye(4, dtype=torch.float64)[index], step=1e-4, rtol=1e-3, atol=1e-6
        )


@pytest.mark.parametrize("voxel_effects", ["plain", "offres", "excitation"])
def test_prepared_adapter_batched_eulerian_full_velocity_adjoints(voxel_effects):
    from test_imaging_mr_extensions import BOUNDS, flow_frames, protocol

    from cardioforger.imaging.mr.tensor_acquisition_adapter import (
        PreparedRasterAcquisition,
    )
    from cardioforger.imaging.mr.tensor_flow import eulerian_flow_factors
    from cardioforger.imaging.renderers import MRRenderer

    proto = protocol(
        sequence="pc",
        slice_thickness_m=0.02,
        pc={"venc_m_s": 0.05, "direction": "through_plane"},
        flow={"t_inflow_s": 0.08, "v_dephase_m_s": 0.05},
        **(
            {"off_resonance": {"offset_hz": 12.0}}
            if voxel_effects == "offres"
            else {
                "excitation": {
                    "b1_scale": 0.93,
                    "linear_per_m": [0.2, -0.3, 0.1],
                    "slice_profile": "cosine",
                }
            }
            if voxel_effects == "excitation"
            else {}
        ),
    )
    mesh, materials, frames = flow_frames((0.001, 0.003, 0.005), "cpu")
    renderer = MRRenderer(0.008, BOUNDS, seed=7)
    adapter = PreparedRasterAcquisition(
        renderer.start(renderer.prepare(mesh, materials, proto, "cpu"), frames), prepare_flow=True
    )

    def evaluate(material_execution, flow_execution, change):
        table = (adapter.materials() * (1 + change * 0.03)).requires_grad_()
        controls = {k: v.requires_grad_() for k, v in adapter.controls().items()}
        velocity = [(v.clone() * (1 + change * 0.04)).requires_grad_() for v in adapter.velocity]
        result = adapter(
            table,
            controls=controls,
            velocity_volumes=velocity,
            material_execution=material_execution,
            flow_execution=flow_execution,
            flow_operator=eulerian_flow_factors if flow_execution == "reference" else None,
        )
        weight = torch.linspace(0.3, 1.2, result.kspace.numel()).reshape(result.kspace.shape)
        loss = (result.kspace.real.double() * weight).mean() + (
            result.kspace.imag.double().square() * weight
        ).mean()
        gradients = torch.autograd.grad(
            loss, (table, *controls.values(), *velocity), allow_unused=True
        )
        assert all(g is not None and g.norm() > 0 for g in gradients[-len(velocity) :])
        return result, gradients

    for change in (0, 1):
        reference, expected = evaluate("volume", "reference", change)
        for flow_execution in ("reference", "stencil", "sparse_stencil", "auto"):
            actual, gradients = evaluate("auto", flow_execution, change)
            for x, y in ((actual.cine, reference.cine), (actual.kspace, reference.kspace)):
                difference = (x - y).abs().double()
                assert difference.max() <= y.abs().max() * 1e-6
                assert (
                    difference.square().mean().sqrt()
                    <= y.abs().double().square().mean().sqrt() * 1e-6
                )
            for x, y in zip(gradients, expected, strict=True):
                if y is None:
                    assert x is None
                    continue
                error = (x - y).abs().double()
                assert error.max() <= y.abs().max() * 1e-6
                assert (
                    error.square().mean().sqrt() <= y.abs().double().square().mean().sqrt() * 1e-6
                )

    with pytest.raises(ValueError, match="no custom operator"):
        adapter(adapter.materials(), flow_execution="stencil", flow_operator=eulerian_flow_factors)
    with pytest.raises(ValueError, match="flow_execution"):
        adapter(adapter.materials(), flow_execution="unknown")


@pytest.mark.parametrize("source_axis", [(0, 0, 1), (1, 0, 0)])
def test_prepared_adapter_rejects_loop_coil_polarization_branch_crossing(source_axis):
    from test_imaging_mr import BOUNDS, phantom

    from cardioforger.imaging.mr.tensor_acquisition_adapter import (
        PreparedRasterAcquisition,
    )
    from cardioforger.imaging.renderers import MRRenderer

    proto = make_protocol(
        phases=1,
        matrix=[4, 4],
        views_per_segment=4,
        coils={
            "count": 2,
            "geometry": "loop",
            "ring_radius_m": 0.09,
            "loop_radius_m": 0.04,
            "b0_axis": source_axis,
        },
    )
    mesh, materials, frames = phantom([0.0] * 9, "cpu")
    renderer = MRRenderer(0.01, BOUNDS, seed=3)
    adapter = PreparedRasterAcquisition(
        renderer.start(renderer.prepare(mesh, materials, proto, "cpu"), frames)
    )
    table = adapter.materials()
    same_branch = torch.tensor(source_axis, dtype=torch.float64) * 2
    same_branch = (same_branch + torch.tensor([0.03, 0.02, 0.01])).requires_grad_()
    actual = adapter(table, controls={"coil_b0_axis": same_branch})
    gradient = torch.autograd.grad(actual.kspace.real.square().sum(), same_branch)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    changed = (1, 0, 0) if source_axis == (0, 0, 1) else (0, 0, 1)
    with pytest.raises(RuntimeError, match="polarization helper branch changed"):
        adapter(table, controls={"coil_b0_axis": torch.tensor(changed, dtype=torch.float64)})
    with pytest.raises(RuntimeError, match="finite and nonzero"):
        adapter(table, controls={"coil_b0_axis": torch.zeros(3, dtype=torch.float64)})


@pytest.mark.parametrize("textured", [False, True])
@pytest.mark.parametrize("changed", [False, True])
def test_role_signal_execution_matches_volume_values_and_gradients(textured, changed):
    from test_imaging_mr import BOUNDS, phantom

    from cardioforger.imaging.mr.tensor_acquisition_adapter import (
        PreparedRasterAcquisition,
    )
    from cardioforger.imaging.renderers import MRRenderer
    from cardioforger.imaging.scene.layer import Scene
    from cardioforger.imaging.scene.texture import TextureLayer, TextureSpec

    proto = make_protocol(phases=1, matrix=[8, 8], views_per_segment=8, noise_relative=0.02)
    mesh, materials, frames = phantom([0.0001 * i for i in range(9)], "cpu")
    scene = None
    if textured:
        spec = TextureSpec.from_dict(
            {
                "schema": 1,
                "provenance": "role versus volume texture fixture",
                "seed": 3,
                "roles": {
                    "myocardium": [
                        {
                            "kind": "isotropic",
                            "correlation_m": 0.006,
                            "mr_pd": 0.2,
                            "mr_t1": 0.1,
                            "mr_t2": 0.2,
                        }
                    ]
                },
            }
        )
        scene = Scene([TextureLayer(spec, mesh, frames[0].positions_m)])
    renderer = MRRenderer(0.005, BOUNDS, seed=3)
    adapter = PreparedRasterAcquisition(
        renderer.start(renderer.prepare(mesh, materials, proto, "cpu", scene=scene), frames)
    )
    baseline = adapter.materials()
    if changed:
        baseline[:, :3] *= torch.tensor([0.91, 1.08, 0.93])
    outputs, gradients = [], []
    for execution in ("volume", "roles", "roles_batched"):
        table = baseline.clone().requires_grad_()
        tr = torch.tensor(3.2 if changed else 3.0, dtype=torch.float64, requires_grad=True)
        pose = torch.tensor([0.0003, -0.0001, 0.0002], dtype=torch.float64, requires_grad=True)
        result = adapter(
            table, controls={"tr_ms": tr, "centre_m": pose}, material_execution=execution
        )
        loss = result.kspace.abs().square().sum() + result.cine.square().sum()
        outputs.append(result)
        gradients.append(torch.autograd.grad(loss, (table, tr, pose)))
    for index in (1, 2):
        torch.testing.assert_close(outputs[0].kspace, outputs[index].kspace, rtol=0, atol=0)
        torch.testing.assert_close(outputs[0].cine, outputs[index].cine, rtol=0, atol=0)
        for reference, candidate in zip(gradients[0], gradients[index], strict=True):
            assert (candidate - reference).abs().max() / reference.abs().max() <= 1e-6
            assert (
                (candidate - reference).square().mean().sqrt() / reference.square().mean().sqrt()
            ) <= 1e-6


def test_prepared_device_defaults_are_owned_immutable_and_graph_free():
    from test_imaging_mr import BOUNDS, phantom

    from cardioforger.imaging.mr.tensor_acquisition_adapter import (
        PreparedRasterAcquisition,
    )
    from cardioforger.imaging.renderers import MRRenderer

    proto = make_protocol()
    mesh, materials, frames = phantom([0.0] * 9, "cpu")
    renderer = MRRenderer(0.01, BOUNDS, seed=3)
    adapter = PreparedRasterAcquisition(
        renderer.start(renderer.prepare(mesh, materials, proto, "cpu"), frames)
    )
    original_table, original_controls = adapter.materials(), adapter.controls()
    original_table.add_(1)
    original_controls["tr_ms"].add_(1)
    assert not torch.equal(original_table, adapter.materials())
    assert not torch.equal(original_controls["tr_ms"], adapter.controls()["tr_ms"])
    # Internal defaults are reused as immutable device constants, not copied back
    # from Python scalars or retained from an earlier optimizer graph.
    first, second = adapter._controls({}), adapter._controls({})
    assert all(first[key] is second[key] for key in first)
    assert all(not value.requires_grad and value.grad_fn is None for value in first.values())
    adapter._control_defaults["tr_ms"].add_(1)
    with pytest.raises(RuntimeError, match="changed"):
        adapter(adapter.materials())


@pytest.mark.parametrize("execution", ["roles", "roles_batched"])
def test_explicit_role_execution_rejects_selected_zero_voxel_effect_block(execution):
    from test_imaging_mr import BOUNDS, phantom

    from cardioforger.imaging.mr.tensor_acquisition_adapter import (
        PreparedRasterAcquisition,
    )
    from cardioforger.imaging.renderers import MRRenderer

    proto = make_protocol(off_resonance={"offset_hz": 0.0})
    mesh, materials, frames = phantom([0.0] * 9, "cpu")
    renderer = MRRenderer(0.01, BOUNDS, seed=3)
    adapter = PreparedRasterAcquisition(
        renderer.start(renderer.prepare(mesh, materials, proto, "cpu"), frames)
    )
    with pytest.raises(ValueError, match="no selected voxel effects"):
        adapter(adapter.materials(), material_execution=execution)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rss_matches_existing_signal_and_has_finite_zero_power_gradients(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    images = (
        torch.tensor(
            [[0j, 1e-30j, 3 + 4j], [0j, 1e-30j, 12 + 0j]],
            dtype=torch.complex64,
            device=device,
        )
        .reshape(2, 1, 1, 3)
        .requires_grad_()
    )
    result = combine_rss(images)
    legacy = images.detach().abs().square().sum(-4).sqrt()
    torch.testing.assert_close(result, legacy, atol=0, rtol=0)
    result.sum().backward()
    expected = torch.zeros_like(images)
    expected[..., 2] = images.detach()[..., 2] / 13
    torch.testing.assert_close(images.grad, expected)


def test_loop_field_blocks_equal_the_whole_matrix_without_autograd():
    from cardioforger.imaging.mr import tensor_acquisition_effects as effects

    generator = torch.Generator().manual_seed(3)
    coil_count, segments = 8, coils.SEGMENTS
    ring = torch.randn(coil_count, segments, 3, generator=generator, dtype=torch.float64) * 0.1
    tangents = torch.randn(coil_count, segments, 3, generator=generator, dtype=torch.float64)
    # more pixels than one block holds (4096 for the standard eight coils)
    points = torch.randn(9000, 3, generator=generator, dtype=torch.float64) * 0.1
    with torch.no_grad():
        blocked = effects._loop_field(points, ring, tangents)
    assert torch.equal(blocked, effects._coil_quadrature(points, ring, tangents))
