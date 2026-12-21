"""Scoped pressure provider reuse preserves backing-store bounds and lifetimes."""

from types import SimpleNamespace as NS

import pytest
import torch
from test_imaging_us import small_protocol

from cardioforger.imaging.us import pressure_source_cache
from cardioforger.imaging.us.pressure_source_cache import PressureSourceCache


def test_cache_accounts_entire_shared_backing_storage_and_never_exceeds_limit():
    backing = torch.arange(100, dtype=torch.float32)
    limited = PressureSourceCache(399)
    assert limited.get("first", lambda: backing[:1]).numel() == 1
    assert not limited.values and limited.bytes == 0
    cache = PressureSourceCache(400)
    first = cache.get("first", lambda: backing[:1])
    second = cache.get("second", lambda: backing[1:2])
    assert cache.bytes == cache.metadata["peak_bytes"] == 400
    assert cache.get("first", lambda: pytest.fail("cache hit rebuilt")) is first
    assert second.untyped_storage().data_ptr() == first.untyped_storage().data_ptr()
    cache.clear()
    assert not cache.values and not cache.storages and cache.bytes == 0
    assert cache.metadata["released_after_call"]


def test_optional_geometry_does_not_consume_reserved_provider_capacity():
    cache = PressureSourceCache(80)
    cache.reserved_provider_bytes = 64
    optional = cache.get("geometry", lambda: torch.zeros(8), optional=True)
    assert optional.numel() == 8 and "geometry" not in cache.values
    value = cache.get("provider", lambda: torch.zeros(16), provider_rows=1, provider_row_bytes=64)
    assert value.numel() == 16 and cache.bytes == 64
    assert cache.reserved_provider_bytes == 0


def test_scope_clears_after_failure_and_never_reuses_a_previous_forward(monkeypatch):
    monkeypatch.setattr(pressure_source_cache, "eligible", lambda bound: True)
    frame = NS(engine=NS(pressure_tile_source_cache_bytes=1024))
    with (
        pytest.raises(RuntimeError, match="controlled failure"),
        pressure_source_cache.pressure_source_scope(frame) as first,
    ):
        first.get("geometry", lambda: torch.ones(8))
        assert frame._pressure_source_cache is first
        raise RuntimeError("controlled failure")
    assert first.metadata["released_after_call"] and not first.values
    assert not hasattr(frame, "_pressure_source_cache")
    with pressure_source_cache.pressure_source_scope(frame) as second:
        assert second is not first and not second.values
    assert not hasattr(frame, "_pressure_source_cache")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA physical pressure source reuse")
def test_native_row_tiles_reuse_original_sources_and_builtin_provider_tensors(monkeypatch):
    from cardioforger.imaging.us.engine import USEngine
    from cardioforger.imaging.us.pressure_boundary import PressureBoundarySources
    from cardioforger.imaging.us.realism_propagation import PropagationOperator

    p = small_protocol(
        elements=8,
        transmits=1,
        depth_m=0.15,
        lines=2,
        spectrum_support="full",
        attenuation_model="power_law",
    )
    engine = USEngine(p, "cuda:0", deposit="torch")
    engine.fmc_geometry_execution = "auto"
    engine.pressure_bank_limit_bytes = 1
    engine.pressure_row_tile = 2
    q = torch.tensor([[0.001, 0.0002, 0.069], [-0.002, 0.001, 0.072]], device="cuda:0")
    a = q.new_tensor([0.7, -0.4])
    payload = PressureBoundarySources(0, torch.ones_like(q))
    calls = []
    original = PropagationOperator._paths

    def observed(self, *args, **kwargs):
        calls.append(True)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(PropagationOperator, "_paths", observed)
    with torch.no_grad():
        engine.pressure_tile_source_reuse = False
        reference = PropagationOperator(engine, NS(physical_transmit=1)).prepare_frame(
            q, a, pressure_boundary=payload
        )
        expected = reference.simulate_transmit(0)
        uncached_calls = len(calls)
        calls.clear()
        engine.pressure_tile_source_reuse = True
        candidate = PropagationOperator(engine, NS(physical_transmit=1)).prepare_frame(
            q, a, pressure_boundary=payload
        )
        actual = candidate.simulate_transmit(0)
    assert uncached_calls == 5  # one scalar bank plus four directed pressure tiles
    assert len(calls) == 2  # one scalar and one unchanged pressure provider evaluation
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=5e-5)
    info = candidate.formation["pressure"]["pressure_source_reuse"]
    assert info["hits"] >= 3 and info["released_after_call"]
    assert info["peak_bytes"] <= info["limit_bytes"]
    assert not hasattr(candidate, "_pressure_source_cache")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA reference/fitted pressure scope")
def test_reference_gradient_and_custom_provider_requests_bypass_scope():
    from cardioforger.imaging.us.engine import USEngine
    from cardioforger.imaging.us.realism_propagation import PropagationOperator

    engine = USEngine(
        small_protocol(spectrum_support="full", attenuation_model="power_law"),
        "cuda:0",
        deposit="torch",
    )
    q = torch.tensor([[0.001, 0.0002, 0.069]], device="cuda:0")
    frame = NS(
        engine=engine,
        q=q,
        source_A=q.new_ones(1),
        source_W=torch.ones_like(q),
        operator=PropagationOperator(engine, NS(physical_transmit=1)),
    )
    engine.fmc_geometry_execution = "auto"
    assert not pressure_source_cache.eligible(frame)
    with torch.no_grad():
        assert pressure_source_cache.eligible(frame)
        engine.fmc_geometry_execution = "reference"
        assert not pressure_source_cache.eligible(frame)
        engine.fmc_geometry_execution = "auto"
        frame.source_A.requires_grad_()
        assert not pressure_source_cache.eligible(frame)
        frame.source_A = q.new_ones(1)
        frame.operator.shadow_provider = lambda points, elements: points.new_ones(
            len(points), len(elements) + 1
        )
        assert not pressure_source_cache.eligible(frame)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA fitted-chest pressure tile reuse")
def test_fitted_chest_shader_and_pressure_cache_match_uncached_reference():
    import numpy as np
    from test_imaging_chest import layer
    from test_imaging_us_realism_propagation import Payload

    from cardioforger.imaging.us.engine import USEngine
    from cardioforger.imaging.us.realism_paths import ThoraxShadowPaths
    from cardioforger.imaging.us.realism_propagation import PropagationOperator

    chest = layer()
    chest.device = "cuda:0"
    e = USEngine(
        small_protocol(
            elements=4,
            transmits=1,
            lines=3,
            samples_axial=16,
            spectrum_support="full",
            attenuation_model="power_law",
        ),
        "cuda:0",
    )
    e.stream_pressure_rows = True
    e.pressure_row_tile = 1
    q = torch.tensor([[0.001, 0.0, 0.005], [-0.001, 0.0, 0.008]], device="cuda:0")
    a = torch.tensor([0.3, 0.2], device="cuda:0")
    w = torch.tensor([[0.2, 0.0, 1.0], [0.1, 0.3, 0.8]], device="cuda:0")
    provider = ThoraxShadowPaths(
        chest,
        [0.0, 0.0, -0.009],
        np.eye(3),
        0.0,
        e.protocol.receive_frequency_hz,
        None,
        0.5,
        execution_policy="auto",
    )
    with torch.no_grad():
        expected_shadow = provider.reference_provider()(q, e.element_x)
        torch.testing.assert_close(provider(q, e.element_x), expected_shadow, rtol=0, atol=0)
        e.pressure_tile_source_reuse = False
        uncached = PropagationOperator(
            e, NS(physical_transmit=1, receive_shadow=1), shadow_provider=provider
        ).prepare_frame(
            q,
            a,
            pressure_boundary=Payload(w),
            pre_shadow_amplitude=a,
            pre_shadow_pressure=Payload(w),
        )
        e.pressure_tile_source_reuse = True
        cached = PropagationOperator(
            e, NS(physical_transmit=1, receive_shadow=1), shadow_provider=provider
        ).prepare_frame(
            q,
            a,
            pressure_boundary=Payload(w),
            pre_shadow_amplitude=a,
            pre_shadow_pressure=Payload(w),
        )
        torch.testing.assert_close(cached.FMC, uncached.FMC, rtol=5e-5, atol=2e-7)
        assert cached.formation["pressure"]["pressure_source_reuse"]["hits"] > 0
        assert cached.formation["pressure"]["pressure_source_reuse"]["released_after_call"]
        # Nested live material controls retain the uncached derivative path.
        provider.alphas = {"nested": torch.tensor(0.3, device="cuda:0", requires_grad=True)}
        assert not pressure_source_cache.eligible(cached)
