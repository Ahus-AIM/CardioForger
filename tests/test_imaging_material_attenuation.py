"""Actual material ownership, signed baseline cancellation and device oracle."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.imaging.us.material_attenuation import (
    MaterialPathAttenuation,
    integrate_segments,
)


def provider(device="cpu", *, unknown=False):
    ids = torch.ones((4, 4, 100), dtype=torch.int32, device=device)
    ids[:, :, 50:] = -1 if unknown else 2
    # Boundaries at .05m are exactly aligned with the midpoint sampling lattice.
    return MaterialPathAttenuation(
        ids,
        (-0.002, -0.002, 0),
        0.001,
        torch.full((1, 1, 1), -1, dtype=torch.int32, device=device),
        [[1, 0, 0, -10], [0, 1, 0, -10], [0, 0, 1, -10]],
        [[10, 20], [2, 6], [30, 60]],
        (10, 20),
        frequency_hz=5e6,
        fundamental_hz=2.5e6,
        receive_hz=5e6,
        step_m=0.0005,
    )


def test_mixed_actual_material_ray_and_unknown_reference_ownership():
    q, elements = torch.tensor([[0, 0, 0.1]], dtype=torch.float64), torch.empty(0)
    for unknown in (False, True):
        paths = provider(unknown=unknown)
        a1, a2, buildup, length = paths.integrate(q, elements)
        expected = integrate_segments(
            [2, 10 if unknown else 30], [6, 20 if unknown else 60], [0.05, 0.05]
        )
        np.testing.assert_allclose(
            [a1.item(), a2.item(), buildup.item()], expected, rtol=2e-14, atol=1e-14
        )
        assert length.item() == pytest.approx(0.1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA material ray adjoint")
def test_compact_environment_matches_wide_ownership_integrals_and_gradients():
    points = torch.tensor(
        [[0.0, 0.0, 0.08], [0.0, 0.0, 0.1]], device="cuda", dtype=torch.float64, requires_grad=True
    )
    receivers = points.new_zeros(1)
    native = torch.full((1, 1, 1), -1, dtype=torch.int32, device=points.device)
    environment = torch.cat((native.new_full((1, 1, 40), 1), native.new_full((1, 1, 50), 2)), dim=2)
    coefficients = points.new_tensor([[10, 20], [2, 6], [30, 60]]).requires_grad_()

    def result(labels):
        paths = MaterialPathAttenuation(
            native,
            (1, 1, 1),
            0.001,
            labels,
            [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1000, 0]],
            coefficients,
            (10, 20),
            frequency_hz=5e6,
            fundamental_hz=2.5e6,
            receive_hz=5e6,
        )
        assert paths.environment.dtype == labels.dtype
        owners = paths.part_ids(points)
        integrals = paths.integrate(points, receivers)
        grads = torch.autograd.grad(sum(value.sum() for value in integrals), (points, coefficients))
        return owners, integrals, grads

    reference = result(environment)
    torch.testing.assert_close(result(environment.short()), reference, rtol=0, atol=0)
    assert reference[0].tolist() == [2, -1]


def test_tx_squared_rx_cancellation_and_ordered_harmonic_buildup():
    paths = provider()
    q, elements = torch.tensor([[0, 0, 0.1]], dtype=torch.float64), torch.empty(0)
    a1, a2, buildup, length = paths.integrate(q, elements)
    tx = paths.at_frequency(2.5e6)(q, elements).double()
    rx = paths(q, elements).double()
    # Native baseline's carrier squared and harmonic RX are both canceled once.
    reference = torch.exp(-40 * length) * length
    value = reference * tx.square() * rx
    expected = torch.exp(-2 * a1 - a2) * buildup
    torch.testing.assert_close(value, expected, rtol=2e-7, atol=1e-12)


def test_known_low_loss_can_exceed_one_but_unknown_cannot_be_water():
    paths = provider(unknown=True)
    q = torch.tensor([[0, 0, 0.04], [0.02, 0, 0.1]], dtype=torch.float64)
    factors = paths(q, torch.empty(0))
    assert factors[0, 0] > 1  # known low-loss first slab
    paths.native.fill_(-1)
    assert paths(q[1:], torch.empty(0)).item() == 1  # whole ray unknown: reference, not water
    assert paths.allow_reference_cancellation


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA material ray adjoint")
def test_live_reference_attenuation_updates_unknown_samples_and_unassigned_ids():
    paths = provider("cuda", unknown=True)
    paths.role_by_id = {1: "myocardium"}
    paths.native[:, :, 75:] = 2  # no declared material assignment for this ID
    q = torch.tensor([[0, 0, 0.1]], device="cuda", dtype=torch.float64)
    reference = q.new_tensor([12.0, 24.0], requires_grad=True)
    ray = paths.with_reference(reference)
    a1, a2, buildup, _ = ray.integrate(q, q.new_empty(0))
    expected = integrate_segments([2, 12], [6, 24], [0.05, 0.05])
    torch.testing.assert_close(
        torch.cat((a1.flatten(), a2.flatten(), buildup.flatten())), q.new_tensor(expected)
    )
    torch.testing.assert_close(
        torch.autograd.grad(a1.sum() + a2.sum(), reference)[0], q.new_full((2,), 0.05)
    )


@pytest.mark.parametrize("strength", [0.0, 0.4, 1.0])
def test_harmonic_pair_reuses_integrals_and_preserves_shadow_strength(monkeypatch, strength):
    from test_imaging_us_harmonic_propagation import engine

    from cardioforger.imaging.us.harmonic_propagation import HarmonicPropagationFrame
    from cardioforger.imaging.us.realism import USRealism
    from cardioforger.imaging.us.realism_propagation import PropagationOperator

    paths = provider()
    tx = paths.at_frequency(2.5e6)
    e = engine()
    config = USRealism(physical_transmit=1, receive_shadow=strength)
    frame = object.__new__(HarmonicPropagationFrame)
    frame.engine = e
    frame.operator = PropagationOperator(e, config, shadow_provider=paths)
    frame.tx_operator = PropagationOperator(e, config, shadow_provider=tx)
    frame.material_pair_statistics = {"paired_queries": 0, "separate_queries": 0}
    q = torch.tensor([[0, 0, 0.04], [0.001, 0, 0.08]], dtype=torch.float64)
    expected = (frame.operator._shadows(q), frame.tx_operator._shadows(q))
    count = 0
    integrate = paths.integrate

    def counted(*args):
        nonlocal count
        count += 1
        return integrate(*args)

    monkeypatch.setattr(paths, "integrate", counted)
    actual = frame._compute_shadows(q)
    assert count == (0 if strength == 0 else 1)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
    # This is one-call reuse, not a cache that could outlive changing ownership.
    paths.native.fill_(-1)
    changed = frame._compute_shadows(q)
    assert all(torch.equal(v, torch.ones_like(v)) for v in changed)


def test_material_pair_refuses_different_integration_inputs():
    paths = provider()
    tx = paths.at_frequency(2.5e6)
    tx.step *= 2
    q = torch.tensor([[0, 0, 0.04]], dtype=torch.float64)
    assert paths.paired_factors(tx, q, torch.empty(0)) is None
    tx = paths.at_frequency(2.5e6)
    tx.native = tx.native.clone()
    assert paths.paired_factors(tx, q, torch.empty(0)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA material ray kernel")
def test_cuda_ray_integrals_match_independent_cpu_midpoint_oracle():
    q = torch.tensor([[0, 0, 0.1], [0.001, 0, 0.08], [0.02, 0.001, 0.1]], dtype=torch.float64)
    elements = torch.tensor([-0.001, 0.001], dtype=torch.float64)
    cpu, cuda = provider(), provider("cuda:0")
    expected = cpu.integrate(q, elements)
    # Preserve the original strict oracle check independently of production precision.
    actual = cuda._cuda(q.cuda(), elements.cuda(), reference=True)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value.cpu(), reference, rtol=2e-13, atol=1e-13)
    for frequency in (2.5e6, 5e6):
        torch.testing.assert_close(
            cuda.at_frequency(frequency)(q.cuda(), elements.cuda()).cpu(),
            cpu.at_frequency(frequency)(q, elements),
            rtol=2e-6,
            atol=1e-7,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA material ray precision")
def test_fp32_paths_preserve_face_ownership_and_final_attenuation():
    cpu, cuda = provider(), provider("cuda:0")
    # Near exact voxel and path-step boundaries; unconstrained FP32 ceil/floor
    # changes ownership or the number of midpoints for these rays.
    q = torch.tensor(
        [[x, 0, z] for x in (-1e-11, 0, 1e-11, 0.002) for z in (0.1 - 1e-11, 0.1, 0.1 + 1e-11)],
        dtype=torch.float64,
    )
    elements = torch.tensor([-0.001, 0.001], dtype=torch.float64)
    for frequency in (2.5e6, 5e6):
        torch.testing.assert_close(
            cuda.at_frequency(frequency)(q.cuda(), elements.cuda()).cpu(),
            cpu.at_frequency(frequency)(q, elements),
            rtol=2e-6,
            atol=1e-7,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA harmonic buildup precision")
@pytest.mark.parametrize("law", [(2.0, 4.0 + 1e-11), (2000.0, 2828.0)])
def test_fp32_buildup_preserves_small_difference_and_large_dynamic_range(law):
    paths = provider("cuda:0")
    paths.native = torch.ones((4, 4, 200), dtype=torch.int32, device="cuda:0")
    paths.coefficients[1] = paths.coefficients.new_tensor(law)
    q = torch.tensor([[0, 0, 0.18]], dtype=torch.float64, device="cuda:0")
    elements = torch.empty(0, device="cuda:0")
    actual = paths.integrate(q, elements)
    oracle = paths._cuda(q, elements, reference=True)
    assert all(bool(torch.isfinite(x).all()) for x in actual)
    for value, expected in zip(actual, oracle, strict=True):
        torch.testing.assert_close(value, expected, rtol=2e-6, atol=1e-7)


def test_only_explicit_material_provider_can_cancel_reference_loss():
    from test_imaging_us_harmonic_propagation import engine

    from cardioforger.imaging.us.realism import USRealism
    from cardioforger.imaging.us.realism_propagation import PropagationOperator

    e = engine()
    config = USRealism(physical_transmit=1, receive_shadow=1)
    q = torch.tensor([[0, 0, 0.04]], dtype=torch.float64)
    unqualified = PropagationOperator(
        e, config, shadow_provider=lambda q, x: q.new_full((len(q), len(x) + 1), 2)
    )
    with pytest.raises(ValueError, match="explicit material reference cancellation"):
        unqualified._shadows(q)
    qualified = PropagationOperator(e, config, shadow_provider=provider())
    assert qualified._shadows(q).max() > 1


def test_material_cancellation_rejects_unrepresentable_gain():
    paths = provider()
    paths.reference = (1e6, 1e6)
    with pytest.raises(ValueError, match="unrepresentable"):
        paths(torch.tensor([[0, 0, 0.04]], dtype=torch.float64), torch.empty(0))
    assert math.isfinite(paths.spacing)


def test_role_scales_match_native_attenuation_power_law():
    paths = provider()
    paths.role_by_id = {1: "muscle", 2: "lung"}
    roles = {
        "muscle": SimpleNamespace(attenuation_power=1.4),
        "lung": SimpleNamespace(attenuation_power=0.9),
    }
    amplitude = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    power = torch.tensor(1.1, dtype=torch.float64, requires_grad=True)
    scaled = paths.with_role_scales(
        {
            ("muscle", "attenuation_db_cm_at_1mhz"): amplitude,
            ("muscle", "attenuation_power"): power,
        },
        roles,
    )
    expected = paths.coefficients.clone()
    frequency = torch.tensor([2.5, 5.0], dtype=expected.dtype)
    expected[1] *= 0.7 * frequency.pow(1.4 * 0.1)
    torch.testing.assert_close(scaled.coefficients, expected)
    g_amplitude, g_power = torch.autograd.grad(scaled.coefficients.sum(), (amplitude, power))
    torch.testing.assert_close(g_amplitude, expected[1].sum() / 0.7)
    torch.testing.assert_close(g_power, (expected[1] * 1.4 * frequency.log()).sum())
    assert scaled.native is paths.native and scaled.affine is paths.affine


def test_native_ownership_and_unknown_override_static_environment():
    paths = provider()
    paths.environment = torch.tensor([[[2]]], dtype=torch.int32)
    paths.affine = torch.tensor(
        [[0, 0, 0, 0.5], [0, 0, 0, 0.5], [0, 0, 0, 0.5]], dtype=torch.float64
    )
    q = torch.tensor([[0, 0, 0.02], [0, 0, 0.08], [0.1, 0, 0.08]], dtype=torch.float64)
    assert paths.part_ids(q).tolist() == [1, 2, 2]
    paths.native.fill_(-1)
    # Unknown native coverage remains unknown instead of becoming static water/blood.
    assert paths.part_ids(q).tolist() == [-1, -1, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA material ray adjoint")
@pytest.mark.parametrize("law", [(2.0, 6.0), (2.0, 4.0 + 1e-11), (2000.0, 2828.0)])
def test_cuda_material_ray_vjp_matches_branch_fixed_torch_recurrence(law):
    paths = provider("cuda:0")
    paths.coefficients[1] = paths.coefficients.new_tensor(law)
    q = torch.tensor(
        [[0.001, 0.0012, 0.07361], [0.0023, -0.0002, 0.09061]],
        device="cuda",
        dtype=torch.float64,
        requires_grad=True,
    )
    elements = torch.tensor([-0.00081, 0.00102], device="cuda", dtype=q.dtype, requires_grad=True)
    coefficients = paths.coefficients.clone().requires_grad_()
    actual = paths.with_coefficients(coefficients).integrate(q, elements)
    with torch.no_grad():
        nominal = paths.integrate(q, elements)
    for received, expected in zip(actual, nominal, strict=True):
        torch.testing.assert_close(received, expected, rtol=0, atol=0)

    origins = torch.nn.functional.pad(elements, (1, 0))
    delta = q[:, None, :] - torch.stack(
        (origins, torch.zeros_like(origins), torch.zeros_like(origins)), dim=-1
    )
    expected = [[] for _ in range(4)]
    for i, point in enumerate(q.detach()):
        for j, x in enumerate(origins.detach()):
            separation = delta[i, j].norm()
            count = math.ceil(float(separation.detach()) / paths.step)
            fraction = (torch.arange(count, device="cuda", dtype=q.dtype) + 0.5) / count
            start = torch.stack((x, x.new_zeros(()), x.new_zeros(())))
            ids = paths.part_ids(start + fraction[:, None] * (point - start))
            materials = torch.where(
                (ids >= 0)[:, None],
                coefficients[ids.long().clamp_min(0)],
                q.new_tensor(paths.reference),
            )
            ds = separation / count
            buildup = separation.new_zeros(())
            for a1, a2 in materials.unbind():
                difference = a2 - 2 * a1
                u = difference * ds
                if abs(float(u.detach())) < 1e-4:
                    local = ds * (1 - u / 2 + u.square() / 6 - u.pow(3) / 24)
                else:
                    local = -torch.expm1(-u) / difference
                buildup = buildup * torch.exp(-u) + local
            contributions = (*tuple(materials.sum(0) * ds), buildup, separation)
            for column, value in zip(expected, contributions, strict=True):
                column.append(value)
    expected = [torch.stack(column).reshape_as(actual[0]) for column in expected]
    weights = [o.detach().abs().amax().clamp_min(1).reciprocal() for o in expected]
    for i, (received, target, weight) in enumerate(zip(actual, expected, weights, strict=True)):
        inputs = (q, elements, coefficients) if i < 3 else (q, elements)
        grads = torch.autograd.grad((received * weight).sum(), inputs, retain_graph=i < 3)
        oracle = torch.autograd.grad((target * weight).sum(), inputs, retain_graph=i < 3)
        for got, want in zip(grads, oracle, strict=True):
            torch.testing.assert_close(got, want, rtol=8e-5, atol=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA shared material paths")
@pytest.mark.parametrize("fixed_zero", [False, True])
@pytest.mark.parametrize("carrier_reuse", [False, True])
def test_live_harmonic_paths_reuse_the_same_derivatives_for_both_source_channels(
    fixed_zero, carrier_reuse
):
    from test_imaging_us_harmonic_propagation import engine

    from cardioforger.imaging.us.pressure_boundary import PressureBoundarySources
    from cardioforger.imaging.us.propagation import USAberration
    from cardioforger.imaging.us.realism import USRealism
    from cardioforger.imaging.us.realism_propagation import PropagationOperator

    e = engine(
        "cuda",
        transmits=2,
        aberration=USAberration(delay_rms_s=2e-8, screen_depth_m=0.0005),
        realism=USRealism(physical_transmit=1, receive_shadow=1, pressure_boundary=1),
    )
    q = torch.tensor([[0.001, 0.0, 0.04], [-0.001, 0.001, 0.056]], device="cuda")
    q.requires_grad_()
    amplitudes = torch.tensor([0.7, 0.1], device="cuda", requires_grad=True)
    vectors = torch.tensor([[0.01, 0.02, 0.12]], device="cuda", requires_grad=True)
    # Match the prototype carrier frequencies while keeping its heterogeneous columns.
    tracer = provider("cuda")
    tracer.frequency = tracer.receive = e.protocol.receive_frequency_hz
    tracer.fundamental = e.protocol.center_frequency_hz

    def run(reuse):
        excluded = torch.tensor([fixed_zero], device=q.device)
        payload = PressureBoundarySources(1, vectors, excluded if reuse else None)
        a = torch.cat((amplitudes[:1], amplitudes[1:].masked_fill(excluded, 0)))
        operator = PropagationOperator(e, shadow_provider=tracer)
        if carrier_reuse:
            operator.chunk = 1
        frame = operator.prepare_frame(
            q,
            a,
            pressure_boundary=payload,
            pre_shadow_amplitude=a,
            pre_shadow_pressure=payload,
        )
        assert frame.shared_path_tiles is not None
        assert (frame.shared_carrier_drives is not None) is carrier_reuse
        assert frame.shared_path_tiles[0][0][0].dtype == torch.float32
        assert len(frame.scalar[0]) == (1 if fixed_zero and reuse else 2)
        assert len(frame.pressure[0]) == len(vectors)
        if not reuse:
            frame.shared_path_tiles = None
        cache_before = frame.material_pair_statistics["paired_queries"]
        result = torch.stack([frame.simulate_transmit(t) for t in range(2)])
        assert (frame.material_pair_statistics["paired_queries"] == cache_before) is reuse
        grads = torch.autograd.grad(result.abs().square().sum(), (q, amplitudes, vectors))
        return result, grads

    result, gradients = run(True)
    reference, reference_gradients = run(False)
    if carrier_reuse:
        # Use the native batched carrier's independent complex64 parity gate.
        assert (result - reference).norm() < 1e-6 * reference.norm()
    else:
        torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-9)
    for gradient, reference in zip(gradients, reference_gradients, strict=True):
        torch.testing.assert_close(gradient, reference, rtol=2e-4, atol=1e-7)
