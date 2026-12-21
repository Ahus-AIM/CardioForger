"""Reusable geometry preserves fresh physical graphs and rejects stale bindings."""

from dataclasses import replace

import pytest
import torch
from test_imaging_us_tensor_scene import _case


def _scene(physical=True):
    scene, vertices = _case(physical=physical)
    scene.engine.protocol = replace(
        scene.engine.protocol,
        realism=replace(scene.engine.protocol.realism, myocardial_delay=0.8),
    )
    scene = replace(scene, myocardial_cells=scene.tissue.aniso_reference[2])
    return scene, vertices, vertices.new_zeros(3), torch.eye(3, dtype=vertices.dtype)


@pytest.mark.parametrize("strength", [0.0, 0.8])
def test_fixed_geometry_preserves_output_and_fresh_material_gradients(strength):
    scene, v, origin, rotation = _scene()
    cache = scene.prepare_fixed_geometry(v, origin, rotation)
    assert cache.formation_interpolator == "auto"

    def evaluate(use_cache, value):
        scale = v.new_tensor(0.9, requires_grad=True)
        fibre = v.new_tensor(value, requires_grad=True)
        speed = v.new_tensor(1580.0, requires_grad=True)
        options = dict(
            tissue_amplitude=scene.tissue.amplitude * scale,
            anisotropy_strength=fibre,
            myocardial_speed_m_s=speed,
        )
        frame = (
            cache.prepare(**options) if use_cache else scene.prepare(v, origin, rotation, **options)
        )
        result = frame.render(1.0)
        gradients = torch.autograd.grad(result.polar.abs().square().sum(), (scale, fibre, speed))
        return result, gradients

    for _ in range(2):
        reference, expected = evaluate(False, strength)
        result, actual = evaluate(True, strength)
        torch.testing.assert_close(result.polar, reference.polar, rtol=0, atol=0)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    assert cache.metadata["hits"] > 0
    assert cache.metadata["parameter_graphs_retained"] == 0


def test_fixed_geometry_mutation_and_gradient_requests_fail_explicitly():
    scene, v, origin, rotation = _scene()
    with pytest.raises(ValueError, match="cannot require gradients"):
        scene.prepare_fixed_geometry(v.clone().requires_grad_(), origin, rotation)
    cache = scene.prepare_fixed_geometry(v, origin, rotation)
    with pytest.raises(ValueError, match="Geometry controls"):
        cache.prepare(fibre_reference=scene.tissue.aniso_reference[0])
    v.add_(0.001)
    with pytest.raises(RuntimeError, match="tensor changed"):
        cache.prepare()


def test_fixed_geometry_acquisition_and_sampling_bindings_invalidate():
    scene, v, origin, rotation = _scene()
    cache = scene.prepare_fixed_geometry(v, origin, rotation)
    scene.tissue.seed += 1
    with pytest.raises(RuntimeError, match="bindings changed"):
        cache.prepare()
    cache = scene.prepare_fixed_geometry(v, origin, rotation)
    scene.engine.protocol = replace(scene.engine.protocol, attenuation_db_cm_mhz=0.4)
    with pytest.raises(RuntimeError, match="acquisition changed"):
        cache.prepare()


def test_fixed_geometry_memory_cap_recomputes_without_changing_output():
    scene, v, origin, rotation = _scene()
    cache = scene.prepare_fixed_geometry(v, origin, rotation, max_cache_bytes=0)
    actual = cache.prepare().render(1.0)
    reference = scene.prepare(v, origin, rotation).render(1.0)
    torch.testing.assert_close(actual.polar, reference.polar, rtol=0, atol=0)
    assert cache.metadata["cache_bytes"] == 0
    assert cache.metadata["uncached_values"] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Fixed geometry CUDA FMC/path parity")
def test_cuda_fixed_geometry_reuses_paths_and_screen_with_fresh_controls():
    from cardioforger.imaging.us.propagation import USAberration

    device = f"cuda:{min(1, torch.cuda.device_count() - 1)}"
    scene, v = _case(device, physical=True)
    scene.engine.protocol = replace(
        scene.engine.protocol,
        aberration=USAberration(delay_rms_s=0.02e-6),
        realism=replace(scene.engine.protocol.realism, myocardial_delay=0.8),
    )
    scene = replace(scene, myocardial_cells=scene.tissue.aniso_reference[2])
    origin, rotation = v.new_zeros(3), torch.eye(3, dtype=v.dtype, device=v.device)
    cache = scene.prepare_fixed_geometry(v, origin, rotation, cache_device="device")

    def evaluate(fixed, rms_value):
        speed = v.new_tensor(1580.0, requires_grad=True)
        rms = v.new_tensor(rms_value, requires_grad=True)
        scale = v.new_tensor(0.9, requires_grad=True)
        fibre = v.new_tensor(0.8, requires_grad=True)
        controls = dict(
            tissue_amplitude=scene.tissue.amplitude * scale,
            anisotropy_strength=fibre,
            myocardial_speed_m_s=speed,
            acoustic_controls=dict(aberration_rms_s=rms),
        )
        frame = (
            cache.prepare(**controls) if fixed else scene.prepare(v, origin, rotation, **controls)
        )
        result = frame.render(1.0)
        loss = result.polar.abs().square().sum()
        return result, torch.autograd.grad(loss, (speed, rms, scale, fibre))

    for rms in (0.02e-6, 0.0):
        reference, gradients = evaluate(False, rms)
        actual, cached_gradients = evaluate(True, rms)
        torch.testing.assert_close(actual.polar, reference.polar, rtol=0.001, atol=1e-8)
        for a, b in zip(cached_gradients, gradients, strict=True):
            torch.testing.assert_close(a, b, rtol=0.005, atol=1e-8)
    assert cache.metadata["hits"] > 0


def test_fixed_geometry_returned_coordinates_cannot_silently_corrupt_cache():
    scene, v, origin, rotation = _scene(physical=False)
    cache = scene.prepare_fixed_geometry(v, origin, rotation)
    first = cache.prepare()
    first.positions_probe.add_(0.001)
    with pytest.raises(RuntimeError, match="tensor changed"):
        cache.prepare()


def test_provider_runtime_cache_fill_is_not_a_geometry_change():
    from types import SimpleNamespace

    scene, v, origin, rotation = _scene()
    provider = SimpleNamespace(_shadow_cuda_cache=(None, None), shadow_geometry_backend="auto")
    scene = replace(scene, shadow_layer=provider)
    cache = scene.prepare_fixed_geometry(v, origin, rotation)
    provider._shadow_cuda_cache = ("compiled", "device")
    cache.validate()
    provider.shadow_geometry_backend = "fp64"
    with pytest.raises(RuntimeError, match="shadow_geometry_backend"):
        cache.validate()


@pytest.mark.parametrize("scale_value,pressure_value", [(0.9, 0.7), (0.0, 0.0), (0.9, 1.2)])
def test_prepared_fixed_scalar_sources_match_reference_and_zero_gradients(
    scale_value, pressure_value
):
    from test_imaging_us_realism_renderer import _tiny_case

    from cardioforger.imaging.us.tensor_scene import PreparedTensorUSScene

    _, prepared, frames, _, _ = _tiny_case("frame_snapshot")
    adapter = PreparedTensorUSScene(prepared)
    v = torch.tensor(frames[0].positions_m, dtype=torch.float64)
    cache = adapter.prepare_fixed_geometry(v)

    def evaluate(fixed):
        scale, fibre, pressure = [
            v.new_tensor(x, requires_grad=True) for x in (scale_value, 0.8, pressure_value)
        ]
        options = dict(anisotropy_strength=fibre, pressure_strength=pressure)
        frame = (
            cache.prepare(amplitude_scale=scale, **options)
            if fixed
            else adapter.prepare(v, source_amplitude=adapter.amplitude * scale, **options)
        )
        result = frame.render(1.0)
        loss = result.polar.abs().square().sum()
        gradients = torch.autograd.grad(loss, (scale, fibre, pressure), allow_unused=True)
        return frame, result, gradients

    for _ in range(2):
        expected_frame, expected, gradients = evaluate(False)
        actual_frame, actual, compact = evaluate(True)
        torch.testing.assert_close(
            actual_frame.pre_shadow_amplitude,
            expected_frame.pre_shadow_amplitude,
            rtol=1e-6,
            atol=1e-8,
        )
        torch.testing.assert_close(actual.polar, expected.polar, rtol=1e-6, atol=1e-8)
        for a, b in zip(compact, gradients, strict=True):
            if b is None:
                assert a is None or a == 0
            else:
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-8)
    with pytest.raises(ValueError, match="either amplitude_scale"):
        cache.prepare(amplitude_scale=v.new_tensor(1.0), source_amplitude=adapter.amplitude)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA fixed-source scalar material VJPs")
@pytest.mark.parametrize("zero", [False, True])
@pytest.mark.parametrize("gaussian", [False, True])
@pytest.mark.parametrize("interpolator", ["kb6", "auto"])
@pytest.mark.parametrize("power_value", [2.0, 4.0, 4.5])
def test_cuda_fixed_scalar_source_vjps_preserve_all_ten_material_controls(
    zero, gaussian, interpolator, power_value
):
    from cardioforger.imaging.us.surfaces import SurfaceScatterers

    device = f"cuda:{min(1, torch.cuda.device_count() - 1)}"
    scene, v = _case(device, physical=True)
    cells = scene.tissue.aniso_reference[2]
    triangle = torch.tensor([[0, 1, 2], [0, 1, 2]], device=device)
    cross = torch.cross(v[1] - v[0], v[2] - v[0], dim=0).norm()
    surfaces = SurfaceScatterers(
        vertex_ids=triangle,
        barycentric=v.new_full((2, 3), 1 / 3),
        group=torch.zeros(2, dtype=torch.int8, device=device),
        weight=v.new_tensor([0.03, 0.02]),
        reference_twice_area_m2=cross.expand(2),
        lobe_power=4,
        seed=1,
        summary={},
        outside_role="fat",
        node_count=len(v),
        normal_orientation=torch.tensor([1, 0], dtype=torch.int8, device=device),
        contrast_sign=torch.ones(2, dtype=torch.int8, device=device),
        polarity_scope={"qualified": True},
    )
    scene.engine.protocol = replace(
        scene.engine.protocol, realism=replace(scene.engine.protocol.realism, myocardial_delay=0.8)
    )
    scene = replace(scene, surfaces=surfaces, myocardial_cells=cells)
    origin, rotation = v.new_zeros(3), torch.eye(3, dtype=v.dtype, device=device)
    cache = scene.prepare_fixed_geometry(
        v, origin, rotation, cache_device="device", formation_interpolator=interpolator
    )

    def evaluate(fixed):
        controls = [
            v.new_tensor(x, requires_grad=True)
            for x in (
                0.0 if zero else 0.9,
                1580.0,
                0.0 if zero else 0.8,
                0.0 if zero else 0.7,
                power_value,
                0.4,
                1.0e6 if interpolator == "auto" else 0.8e6,
                0.0 if zero else 2e-8,
                0.0 if zero else 0.2,
                0.4,
            )
        ]
        scale, speed, fibre, pressure, power, alpha, rolloff, rms, reverb, decay = controls
        options = dict(
            myocardial_speed_m_s=speed,
            anisotropy_strength=fibre,
            pressure_strength=pressure,
            acoustic_controls=dict(
                myocardial_power=power,
                attenuation_db_cm_mhz=alpha,
                receiver_rolloff_hz=rolloff,
                aberration_rms_s=rms,
                reverberation_strength=reverb,
                reverberation_decay=decay,
            ),
        )
        if fixed:
            frame = cache.prepare(_source_amplitude_scale=scale, **options)
        else:
            frame = scene.prepare(
                v, origin, rotation, tissue_amplitude=scene.tissue.amplitude * scale, **options
            )
        result = frame.render(1.0)
        value = frame.propagation._form_cuda(0)[0] if gaussian else result.polar
        gradients = torch.autograd.grad(value.abs().square().sum(), controls)
        return value, gradients, frame

    for block_size in (256, 512):
        cache.formation_block = block_size
        reference, expected, _ = evaluate(False)
        candidate, actual, frame = evaluate(True)
        torch.testing.assert_close(candidate, reference, rtol=0.001, atol=1e-7)
        control_scales = (1.0, 100.0, 1.0, 1.0, 1.0, 0.5, 1e6, 1e-8, 1.0, 1.0)
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            if interpolator == "auto":
                # The experimental family uses the frozen normalized material
                # gate. Keep the original KB6 raw-unit regression below intact.
                torch.testing.assert_close(
                    a * control_scales[i],
                    b * control_scales[i],
                    rtol=0.01,
                    atol=1e-7,
                    msg=f"normalized control {i}: {a} vs {b}",
                )
            else:
                torch.testing.assert_close(
                    a, b, rtol=0.007, atol=1e-7, msg=f"control {i}: {a} vs {b}"
                )
        assert frame.propagation.operator.source_material_vjps
        assert frame.propagation.operator.metadata["formation_interpolator"] == (
            "cubic4" if interpolator == "auto" and not gaussian else "kb6"
        )


def test_prepared_fixed_geometry_tracks_saved_clock_and_source_bindings():
    from test_imaging_us_realism_renderer import _tiny_case

    from cardioforger.imaging.us.tensor_scene import PreparedTensorUSScene

    _, prepared, frames, _, _ = _tiny_case("frame_snapshot")
    adapter = PreparedTensorUSScene(prepared)
    v = torch.tensor(frames[0].positions_m, dtype=torch.float64)
    cache = adapter.prepare_fixed_geometry(v)
    adapter.reference_frame.positions_m.setflags(write=True)
    adapter.reference_frame.positions_m[0, 0] += 1e-5
    with pytest.raises(RuntimeError, match="array changed"):
        cache.validate()
    cache = adapter.prepare_fixed_geometry(v)
    prepared.scene["blood"] = object()
    with pytest.raises(RuntimeError, match="bindings changed"):
        cache.validate()


def test_fixed_geometry_invalidates_replaced_engine_ports_and_changed_aperture():
    scene, v, origin, rotation = _scene()
    cache = scene.prepare_fixed_geometry(v, origin, rotation)
    scene.engine.element_x = scene.engine.element_x.clone()
    with pytest.raises(RuntimeError, match="bindings changed"):
        cache.validate()
    cache = scene.prepare_fixed_geometry(v, origin, rotation)
    scene.engine.scheme._delay[0].add_(1e-8)
    with pytest.raises(RuntimeError, match="tensor changed"):
        cache.validate()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA bounded receiver-bank scratch")
def test_receiver_bank_row_scratch_is_exact_and_preserves_storage():
    from cardioforger.imaging.us.realism_propagation import _canonical_impulse_bank

    device = f"cuda:{min(1, torch.cuda.device_count() - 1)}"
    sizes = [5, 3, 1]
    channels, classes, samples = 2, 4, 128
    lengths = [channels * classes * r * samples for r in sizes]
    offsets = [0, lengths[0], lengths[0] + lengths[1]]
    source = torch.randn(sum(lengths), device=device)
    expected = _canonical_impulse_bank(
        source.clone(), sizes, offsets, channels, classes, samples, conversion="full"
    )
    actual = source.clone()
    pointer = actual.data_ptr()
    returned = _canonical_impulse_bank(
        actual, sizes, offsets, channels, classes, samples, conversion="row"
    )
    assert returned.data_ptr() == pointer
    torch.testing.assert_close(returned, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA compact material path primals")
def test_fixed_myocardial_primal_does_not_save_a_second_dense_basis():
    from types import SimpleNamespace

    from cardioforger.imaging.us.realism_propagation import PropagationOperator

    device = f"cuda:{min(1, torch.cuda.device_count() - 1)}"
    scene, v = _case(device, physical=True)
    origin, rotation = v.new_zeros(3), torch.eye(3, dtype=v.dtype, device=device)
    cache = scene.prepare_fixed_geometry(v, origin, rotation, cache_device="device")
    count, elements = 2048, len(scene.engine.element_x)
    points = v.new_zeros((count, 3), dtype=torch.float32)
    lengths = v.new_full((count, elements + 1), 0.02)
    speed = v.new_tensor(1580.0, requires_grad=True)
    material = v.new_tensor(0.8, requires_grad=True)
    provider = SimpleNamespace(
        chord=lambda points, origins: lengths, delta_s=1 / speed - 1 / 1540.0
    )
    config = SimpleNamespace(physical_transmit=1.0, myocardial_delay=material, receive_shadow=0.0)
    operator = PropagationOperator(
        scene.engine, config, delay_provider=provider, fixed_geometry=cache
    )
    saved = []

    def pack(value):
        saved.append(value.numel())
        return value

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        delay, chief = operator._paths(points, "bounded-basis")
    oracle = lengths * provider.delta_s
    torch.testing.assert_close(delay, material * oracle[:, 1:], rtol=0, atol=0)
    torch.testing.assert_close(chief, material * oracle[:, 0], rtol=0, atol=0)
    assert all(size <= 1 for size in saved)
    chief_basis, element_basis = cache._values[("chord", "bounded-basis")]
    assert operator._path_material_vjps[0][2].data_ptr() == element_basis.data_ptr()
    assert operator._path_material_vjps[1][2].data_ptr() == chief_basis.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA ray fallback policy")
@pytest.mark.parametrize("allow_cpu", [False, True])
def test_cuda_fixed_geometry_cpu_ray_fallback_is_explicit(allow_cpu):
    from unittest.mock import patch

    device = f"cuda:{min(1, torch.cuda.device_count() - 1)}"
    scene, _ = _case(device, physical=True)
    vertices = (
        torch.tensor(
            [
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
                [-1, -1, 2],
                [1, -1, 2],
                [1, 1, 2],
                [-1, 1, 2],
            ],
            dtype=torch.float64,
            device=device,
        )
        * 0.03125
    )
    cells = torch.tensor(
        [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]],
        device=device,
    )
    scene = replace(scene, myocardial_cells=cells)
    origin, rotation = vertices.new_zeros(3), torch.eye(3, dtype=vertices.dtype, device=device)
    cache = scene.prepare_fixed_geometry(
        vertices, origin, rotation, allow_cpu_ray_fallback=allow_cpu
    )
    frame = cache.prepare(physical_transmit_strength=0.0, myocardial_delay_strength=1.0)
    provider = frame.propagation.operator.delay_provider
    boundary = provider.reference.boundary
    assert boundary.fallback_limit == (64 if allow_cpu else 0)
    assert boundary.metadata["cpu_ray_fallback_allowed"] is allow_cpu
    # This binary-exact chief ray crosses a shared face diagonal and an edge.
    point = vertices[4:5].float()
    ports = torch.zeros(1, device=device)
    if allow_cpu:
        provider.chord(point, ports)
        assert cache.metadata["cpu_ray_fallback_rays"] > 0
    else:
        with (
            patch.object(
                boundary.oracle, "exact", side_effect=AssertionError("CPU oracle must not run")
            ) as oracle,
            pytest.raises(RuntimeError, match="CPU myocardial ray fallback disabled"),
        ):
            provider.chord(point, ports)
        oracle.assert_not_called()
        assert cache.metadata["cpu_ray_fallback_rays"] == 0
        assert boundary.metadata["rejected_ambiguous_cuda_rays"] > 0
    assert cache.metadata["cpu_ray_fallback_allowed"] is allow_cpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FMC export orchestration")
def test_fmc_tensor_exports_do_not_repeat_for_each_element_row():
    from types import SimpleNamespace
    from unittest.mock import patch

    import cupy

    from cardioforger.imaging.us.engine import USEngine
    from cardioforger.imaging.us.realism_propagation import PropagationOperator

    device = f"cuda:{min(1, torch.cuda.device_count() - 1)}"
    scene, v = _case(device, physical=True)
    points = scene.tissue.positions(v).float()
    original = cupy.from_dlpack
    counts = []
    for elements in (4, 16):
        engine = USEngine(
            replace(scene.engine.protocol, elements=elements), device, deposit="fused"
        )
        with patch.object(cupy, "from_dlpack", wraps=original) as export:
            result = PropagationOperator(
                engine, SimpleNamespace(physical_transmit=1.0)
            ).prepare_frame(points, scene.tissue.amplitude)
        counts.append(export.call_count)
        assert result.FMC.shape[:2] == (elements, elements)
    assert counts[0] == counts[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA zero-deposit validation")
@pytest.mark.parametrize("receiver_fast", [False, True])
def test_zero_deposits_keep_finite_and_acquisition_bound_validation(receiver_fast):
    import cupy
    import numpy as np

    from cardioforger.imaging.us.realism_propagation import (
        _cuda_module,
        _kb_lut,
        _receiver_module,
    )

    device = f"cuda:{min(1, torch.cuda.device_count() - 1)}"
    index = torch.device(device).index
    q = torch.tensor([[0.0, 0.0, 0.04]], device=device)
    zeros = torch.zeros(1, device=device)
    lens = torch.ones_like(zeros)
    vector = torch.zeros_like(q)
    delay = torch.zeros((1, 1), device=device, dtype=torch.float64)
    shadow = torch.ones((1, 2), device=device)
    mask = torch.zeros(1, device=device, dtype=torch.uint8)
    lut = _kb_lut(device)
    bank = torch.zeros(2 * 8 * 4096, device=device)
    errors = torch.zeros(2, device=device, dtype=torch.int32)
    with torch.cuda.device(index), cupy.cuda.Device(index):
        module = _receiver_module(index) if receiver_fast else _cuda_module(index)
        fn = module.get_function("form_row_receiver_fast" if receiver_fast else "form_row")

    def run():
        errors.zero_()
        tensors = (
            q,
            zeros,
            lens,
            mask,
            vector,
            delay,
            delay.flatten(),
            shadow,
            zeros,
            lut,
            zeros,
            zeros,
            vector,
            bank,
            errors,
        )
        with (
            torch.cuda.device(index),
            cupy.cuda.Device(index),
            cupy.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream),
        ):
            fn(
                (1,),
                (256,),
                (
                    *(cupy.from_dlpack(t) for t in tensors),
                    np.int64(1),
                    np.int32(1),
                    np.int32(0),
                    np.int32(0),
                    np.int32(1),
                    np.int32(4096),
                    np.int32(8),
                    np.int32(len(lut)),
                    np.int32(0),
                    np.int32(0),
                    np.float64(1540),
                    np.float64(20e6),
                    np.float32(0.45),
                    np.float32(4),
                    np.float32(1),
                    np.float32(0.16),
                    np.float64(10200),
                ),
            )
        return errors.cpu().tolist()

    assert run() == [0, 0]
    assert torch.count_nonzero(bank) == 0
    lens.fill_(float("nan"))
    assert run() == [0, 1]
    lens.fill_(1)
    q[:, 2] = 1.0
    assert run() == [1, 0]


@pytest.mark.parametrize("quota", [-1, 1.5, True, "1024", float("nan")])
def test_device_cache_quota_requires_nonnegative_integer(quota):
    scene, v, origin, rotation = _scene()
    with pytest.raises(ValueError, match="max_device_cache_bytes"):
        scene.prepare_fixed_geometry(v, origin, rotation, max_device_cache_bytes=quota)


def test_device_cache_quota_factories_and_cpu_storage_accounting():
    from test_imaging_us_realism_renderer import _tiny_case

    from cardioforger.imaging.us.tensor_scene import PreparedTensorUSScene

    scene, v, origin, rotation = _scene()
    cache = scene.prepare_fixed_geometry(v, origin, rotation, max_device_cache_bytes=0)
    value = torch.arange(8, dtype=torch.float64)
    cached = cache.get("host-data", lambda: (value, value[:3]), host=True)
    assert cached[0] is value
    assert cache.metadata["device_cache_bytes"] == 0
    assert cache.metadata["host_cache_bytes"] == value.untyped_storage().nbytes()
    assert cache.metadata["cache_bytes"] == cache.metadata["host_cache_bytes"]
    _, prepared, frames, _, _ = _tiny_case("frame_snapshot")
    bound = PreparedTensorUSScene(prepared)
    cache = bound.prepare_fixed_geometry(
        torch.tensor(frames[0].positions_m, dtype=torch.float64), max_device_cache_bytes=12345
    )
    assert cache.max_device_cache_bytes == 12345
    assert cache.metadata["max_device_cache_bytes"] == 12345


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unspillable provider quota")
def test_cuda_device_quota_counts_provider_storage_and_retains_total_cache_cap():
    from types import SimpleNamespace

    device = f"cuda:{min(1, torch.cuda.device_count() - 1)}"
    scene, v = _case(device, physical=True)
    origin, rotation = v.new_zeros(3), torch.eye(3, dtype=v.dtype, device=v.device)
    cache = scene.prepare_fixed_geometry(
        v, origin, rotation, cache_device="device", max_device_cache_bytes=8, max_cache_bytes=8
    )
    value = torch.ones(2, device=device)
    provider = cache.get("provider", lambda: SimpleNamespace(buffer=value))
    assert provider.buffer is value
    assert cache.metadata["device_cache_bytes"] == 8
    assert cache.metadata["device_cache_unspillable_bytes"] == 8
    cache.get("over-total", lambda: torch.ones(1, device=device), host=True)
    assert "over-total" not in cache._values
    assert cache.metadata["cache_bytes"] == 8
    assert cache.metadata["uncached_values"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA exact mixed path storage")
def test_cuda_mixed_cache_preserves_complete_image_and_material_gradients():
    device = f"cuda:{min(1, torch.cuda.device_count() - 1)}"
    scene, v = _case(device, physical=True)
    scene.engine.protocol = replace(
        scene.engine.protocol, realism=replace(scene.engine.protocol.realism, myocardial_delay=0.8)
    )
    scene = replace(scene, myocardial_cells=scene.tissue.aniso_reference[2])
    origin, rotation = v.new_zeros(3), torch.eye(3, dtype=v.dtype, device=v.device)
    reference = scene.prepare_fixed_geometry(v, origin, rotation, cache_device="device")

    def evaluate(cache):
        speed = v.new_tensor(1580.0, requires_grad=True)
        rms = v.new_tensor(2e-8, requires_grad=True)
        frame = cache.prepare(
            myocardial_speed_m_s=speed, acoustic_controls=dict(aberration_rms_s=rms)
        )
        result = frame.render(1.0)
        gradients = torch.autograd.grad(result.polar.abs().square().sum(), (speed, rms))
        return result, gradients

    expected, expected_gradients = evaluate(reference)
    quota = reference.metadata["device_cache_unspillable_bytes"]
    mixed = scene.prepare_fixed_geometry(
        v, origin, rotation, cache_device="device", max_device_cache_bytes=quota
    )
    for _ in range(2):
        result, gradients = evaluate(mixed)
        torch.testing.assert_close(result.polar, expected.polar, rtol=0, atol=0)
        torch.testing.assert_close(result.bmode, expected.bmode, rtol=0, atol=0)
        for actual, wanted in zip(gradients, expected_gradients, strict=True):
            torch.testing.assert_close(actual, wanted, rtol=1e-6, atol=1e-10)
    assert mixed.metadata["device_cache_spill_entries"] > 0
    assert mixed.metadata["device_cache_bytes"] <= quota
    assert mixed.metadata["host_cache_bytes"] > 0
