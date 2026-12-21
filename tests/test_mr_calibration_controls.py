"""Calibration-facing inputs are available and differentiable, not calibrated."""

import pytest
import torch
from test_imaging_mr import BOUNDS, make_protocol, phantom

from cardioforger.imaging.mr.tensor_acquisition_adapter import (
    PreparedRasterAcquisition,
)
from cardioforger.imaging.mr.tensor_acquisition_effects import (
    calibration_map,
    coil_sensitivities,
    excitation_flip_deg,
)
from cardioforger.imaging.renderers import MRRenderer

DTYPE = torch.float64


def _adapter(*, effects=True, noise=0.02):
    options = dict(
        phases=1,
        matrix=[6, 6],
        views_per_segment=6,
        noise_relative=noise,
        coils={"count": 2, "geometry": "gaussian", "ring_radius_m": 0.09, "sigma_m": 0.06},
    )
    if effects:
        options.update(
            off_resonance={"offset_hz": 12},
            excitation={"b1_scale": 0.9, "minimum": 0.1, "maximum": 3},
        )
    protocol = make_protocol(**options)
    parts, materials, frames = phantom([0.0001 * i for i in range(9)], "cpu")
    renderer = MRRenderer(0.01, BOUNDS, seed=11)
    return PreparedRasterAcquisition(
        renderer.start(renderer.prepare(parts, materials, protocol, "cpu"), frames)
    )


def _maps():
    xyz = torch.stack(
        torch.meshgrid(*(torch.arange(5, dtype=DTYPE) for _ in range(3)), indexing="ij"), -1
    )
    return {
        "b1_map_relative": 0.9 + (xyz * torch.tensor([0.03, 0.02, 0.01])).sum(-1),
        "b1_map_origin_m": torch.full((3,), -0.08, dtype=DTYPE),
        "b1_map_spacing_m": torch.tensor(0.04, dtype=DTYPE),
        "field_map_hz": 3 + (xyz * torch.tensor([0.9, -0.6, 0.4])).sum(-1),
        "map_origin_m": torch.full((3,), -0.08, dtype=DTYPE),
        "map_spacing_m": torch.full((3,), 0.04, dtype=DTYPE),
    }


def _sensitivity(adapter):
    c = adapter.controls()
    _, pixels = adapter._points(c)
    return coil_sensitivities(
        pixels,
        c["centre_m"],
        c["axes"],
        count=2,
        ring_radius_m=c["coil_ring_radius_m"],
        sigma_m=c["coil_sigma_m"],
    )


def test_machine_contract_defaults_units_and_no_invented_measurements():
    adapter = _adapter()
    contract = adapter.calibration_contract()
    assert contract["materials"]["columns"]["t1_ms"] == "ms"
    assert contract["controls"]["map_spacing_m"]["shape"] == "() or (3,)"
    assert contract["controls"]["receive_sensitivities"]["shape"] == (2, 6, 6)
    assert contract["controls"]["receiver_noise_factor"]["shape"] == (2, 2)
    assert "no Lagrangian" in contract["scope"]
    assert "seed" in contract["discrete"]
    assert "b1_map_relative" not in adapter.controls()
    contract["controls"]["tr_ms"]["unit"] = "corrupted"
    assert adapter.calibration_contract()["controls"]["tr_ms"]["unit"] == "ms"


def _world_receive_maps():
    origin = torch.full((3,), -0.08, dtype=DTYPE)
    spacing = torch.full((3,), 0.04, dtype=DTYPE)
    xyz = (
        torch.stack(
            torch.meshgrid(*(torch.arange(5, dtype=DTYPE) for _ in range(3)), indexing="ij"), -1
        )
        * spacing
        + origin
    )
    maps = torch.stack(
        (
            0.8 + 2 * xyz[..., 0] + 0.5j * xyz[..., 1],
            0.7 - 1.5 * xyz[..., 1] + 1j * (0.3 + xyz[..., 2]),
        )
    )
    return {
        "receive_maps_complex": maps,
        "receive_map_origin_m": origin,
        "receive_map_spacing_m": spacing,
    }


def test_world_receive_maps_match_independent_affine_field_on_live_pixels():
    adapter = _adapter()
    controls = adapter.controls()
    controls["centre_m"] += torch.tensor([0.001, -0.001, 0.002])
    _, points = adapter._points(controls)
    expected = torch.stack(
        (
            0.8 + 2 * points[..., 0] + 0.5j * points[..., 1],
            0.7 - 1.5 * points[..., 1] + 1j * (0.3 + points[..., 2]),
        )
    )
    values = _world_receive_maps()
    world = adapter(adapter.materials(), controls={**controls, **values})
    sliced = adapter(adapter.materials(), controls={**controls, "receive_sensitivities": expected})
    torch.testing.assert_close(world.kspace, sliced.kspace, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(world.cine, sliced.cine, rtol=1e-6, atol=1e-8)


def test_world_complex_receive_map_and_pose_joint_finite_differences():
    adapter = _adapter()
    maps, defaults = _world_receive_maps(), adapter.controls()
    weight = torch.arange(72, dtype=DTYPE).reshape(1, 2, 1, 6, 6) / 72

    def loss(x):
        result = adapter(
            adapter.materials(),
            controls={
                **maps,
                "receive_maps_complex": maps["receive_maps_complex"]
                * (1 + 0.1 * x[0])
                * torch.exp(0.2j * x[1]),
                "receive_map_origin_m": maps["receive_map_origin_m"] + x[2] * 0.002,
                "receive_map_spacing_m": maps["receive_map_spacing_m"] + x[3] * 0.001,
                # Default pixel centers coincide with raster interpolation knots.
                # Check the smooth branch instead of central FD across a kink.
                "centre_m": defaults["centre_m"]
                + torch.tensor([0.0007, 0.0011, 0.0003])
                + x[4] * torch.tensor([0.001, -0.002, 0.001]),
                "fov_m": defaults["fov_m"] + x[5] * 0.002,
            },
        )
        return (
            result.kspace.real * weight + result.kspace.imag * weight.flip(-1)
        ).sum() + result.cine.square().sum()

    x = torch.zeros(6, dtype=DTYPE, requires_grad=True)
    gradient = torch.autograd.grad(loss(x), x)[0]
    assert torch.isfinite(gradient).all() and (gradient.abs() > 1e-8).all()
    for direction in torch.eye(6, dtype=DTYPE):
        step = 0.003
        numeric = (loss(x.detach() + step * direction) - loss(x.detach() - step * direction)) / (
            2 * step
        )
        torch.testing.assert_close((gradient * direction).sum(), numeric, rtol=1e-3, atol=2e-5)


@pytest.mark.parametrize(
    "port", ["receive_maps_complex", "receive_map_origin_m", "receive_map_spacing_m"]
)
def test_world_receive_map_ports_preserve_input_version_checks(port):
    adapter = _adapter()
    maps = _world_receive_maps()
    output = adapter(adapter.materials().requires_grad_(), controls=maps)
    with torch.no_grad():
        maps[port].add_(0.01)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        output.cine.sum().backward()


def test_world_receive_map_bundle_rejects_missing_wrong_shape_and_conflicting_slice_map():
    adapter = _adapter()
    maps = _world_receive_maps()
    for controls in (
        {"receive_maps_complex": maps["receive_maps_complex"]},
        {**maps, "receive_map_spacing_m": torch.tensor(0.0)},
        {**maps, "receive_maps_complex": maps["receive_maps_complex"][:1]},
        {**maps, "receive_sensitivities": _sensitivity(adapter)},
    ):
        with pytest.raises(ValueError):
            adapter(adapter.materials(), controls=controls)


def test_optional_neutral_maps_receive_and_noise_identity_preserve_output():
    adapter = _adapter()
    materials = adapter.materials()
    baseline = adapter(materials)
    c = _maps()
    c["b1_map_relative"] = torch.ones_like(c["b1_map_relative"])
    c["field_map_hz"] = torch.zeros_like(c["field_map_hz"])
    c["receive_sensitivities"] = _sensitivity(adapter)
    c["receiver_noise_factor"] = torch.eye(2, dtype=torch.complex128)
    actual = adapter(materials, controls=c)
    torch.testing.assert_close(actual.kspace, baseline.kspace, rtol=0, atol=0)
    torch.testing.assert_close(actual.cine, baseline.cine, rtol=0, atol=0)


def test_receive_map_scale_is_retained_without_analytic_normalization():
    adapter = _adapter(noise=0)
    sensitivity = _sensitivity(adapter)
    original = adapter(adapter.materials(), controls={"receive_sensitivities": sensitivity})
    scaled = adapter(adapter.materials(), controls={"receive_sensitivities": sensitivity * 2})
    torch.testing.assert_close(scaled.kspace, original.kspace * 2, rtol=0, atol=0)
    torch.testing.assert_close(scaled.cine, original.cine * 2, rtol=0, atol=0)


def test_b1_map_world_sampling_neutral_exterior_and_metadata_gradcheck():
    value = torch.arange(27, dtype=DTYPE).reshape(3, 3, 3) / 70 + 0.8
    point = torch.tensor([[0.12, 0.14, 0.17]], dtype=DTYPE)
    origin = torch.tensor([0.03, 0.04, 0.05], dtype=DTYPE)
    spacing = torch.tensor([0.13, 0.12, 0.14], dtype=DTYPE)
    inputs = tuple(x.requires_grad_() for x in (point, value, origin, spacing))
    assert torch.autograd.gradcheck(
        lambda p, v, o, h: calibration_map(p, v, o, h, exterior=1),
        inputs,
        eps=1e-6,
        atol=1e-8,
        rtol=1e-6,
    )
    outside = calibration_map(point.new_tensor([[10, -10, 20]]), value, origin, spacing, exterior=1)
    torch.testing.assert_close(outside, torch.ones(1, dtype=DTYPE), rtol=0, atol=0)
    # Map times analytic B1, then clamp, then physical RF profile.
    points = torch.tensor([[[0.0, 0.0, 0.0]]], dtype=DTYPE)
    flip = excitation_flip_deg(
        points,
        torch.zeros(3, dtype=DTYPE),
        torch.eye(3, dtype=DTYPE),
        0.008,
        60,
        b1_scale=0.9,
        minimum=0,
        maximum=3,
        b1_map_relative=torch.full((3, 3, 3), 1.2, dtype=DTYPE),
        map_origin_m=torch.full((3,), -0.01, dtype=DTYPE),
        map_spacing_m=0.01,
    )
    torch.testing.assert_close(flip, torch.full((1, 1), 60 * 0.9 * 1.2, dtype=DTYPE))


def test_complex_noise_factor_scales_only_fixed_noise_component():
    adapter = _adapter()
    materials = adapter.materials()
    baseline = adapter(materials)
    noiseless = adapter(materials, controls={"noise_relative": torch.tensor(0.0)})
    scaled = adapter(materials, controls={"receiver_noise_factor": torch.eye(2, dtype=DTYPE) * 2})
    torch.testing.assert_close(
        scaled.kspace - noiseless.kspace,
        2 * (baseline.kspace - noiseless.kspace),
        rtol=1e-5,
        atol=3e-8,
    )


def test_joint_material_map_metadata_receive_noise_gradients_and_fresh_graphs():
    adapter = _adapter()
    table, maps, sensitivity = adapter.materials(), _maps(), _sensitivity(adapter)
    weight = torch.arange(72, dtype=torch.float32).reshape(1, 2, 1, 6, 6) / 72

    def loss(x):
        c = {
            **maps,
            "b1_map_relative": maps["b1_map_relative"] * (1 + 0.05 * x[0]),
            "b1_map_origin_m": maps["b1_map_origin_m"] + x[1] * 0.002,
            "b1_map_spacing_m": maps["b1_map_spacing_m"] + x[2] * 0.001,
            "field_map_hz": maps["field_map_hz"] + x[3] * 4,
            "map_origin_m": maps["map_origin_m"] + x[4] * torch.tensor([0.002, -0.001, 0.001]),
            "map_spacing_m": maps["map_spacing_m"] + x[5] * 0.001,
            "receive_sensitivities": sensitivity * (1 + x[6] * 0.1) * torch.exp(1j * x[7] * 0.2),
            "noise_relative": torch.tensor(0.02) + x[8] * 0.01,
            "receiver_noise_factor": torch.eye(2, dtype=torch.complex128)
            + x[9] * torch.tensor([[0.1, 0.2j], [0.3, -0.1]], dtype=torch.complex128),
        }
        material = table * (1 + x[10] * 0.02)
        output = adapter(material, controls=c)
        return (
            output.cine.square().sum()
            + (output.kspace.real * weight).sum()
            + (output.kspace.imag * weight.flip(-1)).sum() * 0.7
        )

    x = torch.zeros(11, dtype=DTYPE, requires_grad=True)
    derivative = torch.autograd.grad(loss(x), x)[0]
    assert torch.isfinite(derivative).all() and (derivative.abs() > 1e-8).all()
    for direction in torch.eye(11, dtype=DTYPE):
        step = 0.003
        numeric = (loss(x.detach() + step * direction) - loss(x.detach() - step * direction)) / (
            2 * step
        )
        torch.testing.assert_close(
            (derivative * direction).sum(), numeric.double(), rtol=1e-3, atol=2e-5
        )
    for value in (0, 0.01):
        fresh = torch.full((11,), value, dtype=DTYPE, requires_grad=True)
        assert torch.isfinite(torch.autograd.grad(loss(fresh), fresh)[0]).all()


@pytest.mark.parametrize(
    "key",
    [
        "b1_map_relative",
        "b1_map_origin_m",
        "b1_map_spacing_m",
        "field_map_hz",
        "map_origin_m",
        "map_spacing_m",
        "receive_sensitivities",
        "receiver_noise_factor",
    ],
)
def test_calibration_input_mutation_before_backward_is_rejected(key):
    adapter = _adapter()
    controls = {
        **_maps(),
        "receive_sensitivities": _sensitivity(adapter),
        "receiver_noise_factor": torch.eye(2, dtype=DTYPE),
    }
    # Metadata need not itself require grad to retain the caller's version check.
    result = adapter(adapter.materials().requires_grad_(), controls=controls)
    with torch.no_grad():
        controls[key].add_(0.01)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        result.cine.sum().backward()


@pytest.mark.parametrize(
    "key,value",
    [
        ("map_origin_m", torch.zeros(3)),
        ("b1_map_relative", torch.ones(3, 3, 3)),
        ("receive_sensitivities", torch.ones(3, 6, 6, dtype=torch.complex64)),
        ("receive_sensitivities", torch.ones(2, 6, 6)),
        ("receiver_noise_factor", torch.eye(3)),
        ("receiver_noise_factor", torch.eye(2, dtype=torch.int64)),
        ("fov_m", torch.tensor([0.1, -0.1])),
        ("noise_relative", torch.tensor(-0.1)),
        ("tr_ms", torch.tensor([3.0])),
        ("te_ms", torch.tensor(4.0)),
        ("axes", torch.zeros(3, 3)),
        ("susceptibility_b0_axis", torch.zeros(3)),
    ],
)
def test_invalid_calibration_inputs_reject_recoverably(key, value):
    adapter = _adapter()
    with pytest.raises(ValueError):
        adapter(adapter.materials(), controls={key: value})
    assert torch.isfinite(adapter(adapter.materials()).cine).all()


@pytest.mark.parametrize(
    "key,value",
    [
        ("b1_map_spacing_m", torch.tensor(0.0)),
        ("map_spacing_m", torch.tensor([0.01, -0.01, 0.01])),
        ("b1_map_relative", torch.full((5, 5, 5), -1.0)),
        ("field_map_hz", torch.zeros(2, 3)),
        ("map_origin_m", torch.zeros(2)),
        ("b1_map_relative", torch.full((5, 5, 5), float("nan"))),
    ],
)
def test_invalid_map_bundle_domain_or_shape(key, value):
    adapter = _adapter()
    with pytest.raises(ValueError):
        adapter(adapter.materials(), controls={**_maps(), key: value})


def test_absent_map_effect_requires_explicit_preparation():
    adapter = _adapter(effects=False)
    b1 = {key: value for key, value in _maps().items() if key.startswith("b1_")}
    with pytest.raises(ValueError, match="enable_effects"):
        adapter(adapter.materials(), controls=b1)
    enabled = PreparedRasterAcquisition(
        adapter.job, rasters=adapter.rasters, enable_effects=("excitation",)
    )
    assert torch.isfinite(enabled(enabled.materials(), controls=b1).cine).all()


def test_coil_shading_control_reference_gradient_and_bounds():
    adapter = _adapter(noise=0)
    reference = adapter(adapter.materials()).cine
    zero = torch.tensor(0.0, dtype=DTYPE, requires_grad=True)
    actual = adapter(adapter.materials(), controls={"coil_shading_correction": zero}).cine
    assert torch.equal(reference, actual)
    strength = torch.tensor(0.45, dtype=DTYPE, requires_grad=True)

    def objective(value):
        return (
            adapter(adapter.materials(), controls={"coil_shading_correction": value})
            .cine.square()
            .sum()
        )

    analytic = torch.autograd.grad(objective(strength), strength)[0]
    epsilon = 1e-3
    finite = (objective(strength.detach() + epsilon) - objective(strength.detach() - epsilon)) / (
        2 * epsilon
    )
    assert analytic.abs() > 0
    torch.testing.assert_close(analytic, finite.to(analytic), rtol=3e-3, atol=1e-6)
    for value in (-0.1, 1.1):
        with pytest.raises(ValueError, match="shading_correction"):
            adapter(
                adapter.materials(),
                controls={"coil_shading_correction": torch.tensor(value, dtype=DTYPE)},
            )
