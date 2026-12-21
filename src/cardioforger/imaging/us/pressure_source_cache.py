"""Bounded exact reuse within one streamed physical pressure forward call.

This scope is never retained across frames, clocks, retries or fitting graphs.
It preserves original source order and provider tensors. Custom providers and
reference/fitted execution keep the ordinary per-tile formation path.
"""

from contextlib import contextmanager

import torch


def _storage_map(value, result=None):
    result = {} if result is None else result
    if isinstance(value, torch.Tensor) and value.numel():
        storage = value.untyped_storage()
        result[(str(value.device), storage.data_ptr())] = storage.nbytes()
    elif isinstance(value, (tuple, list)):
        for item in value:
            _storage_map(item, result)
    elif isinstance(value, dict):
        for item in value.values():
            _storage_map(item, result)
    return result


class PressureSourceCache:
    """Single-call immutable tensors; account for whole shared backing stores."""

    def __init__(self, limit):
        self.limit = limit
        self.values = {}
        self.storages = {}
        self.bytes = 0
        self.reserved_provider_bytes = 0
        self.metadata = dict(
            execution="bounded forward-call pressure source/provider reuse",
            hits=0,
            misses=0,
            uncached=0,
            peak_bytes=0,
            limit_bytes=limit,
            source_chunks=0,
            provider_rows=0,
            released_after_call=False,
        )

    def get(self, key, build, *, provider_rows=0, optional=False, provider_row_bytes=0):
        if key in self.values:
            self.metadata["hits"] += 1
            return self.values[key]
        self.metadata["misses"] += 1
        value = build()
        stores = _storage_map(value)
        extra = sum(size for identity, size in stores.items() if identity not in self.storages)
        reserve = self.reserved_provider_bytes if optional else 0
        if self.bytes + extra + reserve <= self.limit:
            self.values[key] = value
            self.storages.update(stores)
            self.bytes += extra
            self.metadata["peak_bytes"] = max(self.metadata["peak_bytes"], self.bytes)
        else:
            self.metadata["uncached"] += 1
        if provider_rows:
            self.reserved_provider_bytes = max(
                0, self.reserved_provider_bytes - provider_rows * provider_row_bytes
            )
            self.metadata["provider_rows"] += provider_rows
        return value

    def chunks(self, key, build, elements):
        chunks = self.get(("sources", key), lambda: list(build()))
        if not self.metadata["source_chunks"]:
            self.metadata["source_chunks"] = len(chunks)
            rows = sum(len(chunk[0][0]) for chunk in chunks)
            self.reserved_provider_bytes = rows * (12 * elements + 12)
        return chunks

    def clear(self):
        self.values.clear()
        self.storages.clear()
        self.bytes = 0
        self.reserved_provider_bytes = 0
        self.metadata["released_after_call"] = True


def eligible(bound):
    from cardioforger.imaging.scene.categorical import CategoricalVolume

    from .propagation import DelayScreen
    from .realism_paths import HomogeneousShadowPaths, MyocardialPaths, ThoraxShadowPaths

    engine, operator = bound.engine, bound.operator
    if (
        torch.is_grad_enabled()
        or not bound.q.is_cuda
        or getattr(engine, "fmc_geometry_execution", "reference") != "auto"
        or not getattr(engine, "pressure_tile_source_reuse", True)
        or operator.fixed_geometry is not None
        or operator.support_execution != "global"
        or getattr(operator, "source_material_vjps", ())
        or type(operator.delay_provider) not in (type(None), MyocardialPaths)
        or type(operator.shadow_provider)
        not in (type(None), ThoraxShadowPaths, HomogeneousShadowPaths)
        or (engine.delay_screen is not None and type(engine.delay_screen) is not DelayScreen)
    ):
        return False
    values = [
        bound.q,
        bound.source_A,
        bound.source_W,
        engine.element_x,
        operator.physical,
        operator.material,
        operator.shadow,
        *vars(engine).values(),
    ]
    for provider in (operator.delay_provider, operator.shadow_provider, engine.delay_screen):
        if provider is not None:
            values.extend(vars(provider).values())
    values.extend(vars(engine.elevation).values())
    shadow_layer = getattr(operator.shadow_provider, "layer", None)
    if shadow_layer is not None:
        exclusion = getattr(shadow_layer, "exclusion", None)
        if exclusion is not None:
            values.append(exclusion.distance)
        elif isinstance(shadow_layer, CategoricalVolume):
            values.extend(vars(shadow_layer).values())
            for role in getattr(shadow_layer, "_acoustic_roles", {}).values():
                values.extend(vars(role).values())
        else:
            return False

    def tensors(items):
        for value in items:
            if isinstance(value, dict):
                yield from tensors(value.values())
            elif isinstance(value, (tuple, list)):
                yield from tensors(value)
            elif isinstance(value, torch.Tensor):
                yield value

    if any(
        isinstance(value, torch.Tensor)
        and (
            value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None
        )
        for value in tensors(values)
    ):
        return False
    return not torch.cuda.is_current_stream_capturing()


@contextmanager
def pressure_source_scope(bound):
    """Install one independent call scope; always release its device references."""
    if not eligible(bound):
        yield None
        return
    limit = getattr(bound.engine, "pressure_tile_source_cache_bytes", 1 << 30)
    if type(limit) is not int or limit < 0:
        raise ValueError("Pressure source cache byte limit must be a nonnegative integer")
    cache = PressureSourceCache(limit)
    missing = object()
    previous = getattr(bound, "_pressure_source_cache", missing)
    bound._pressure_source_cache = cache
    try:
        yield cache
    finally:
        cache.clear()
        if previous is missing:
            del bound._pressure_source_cache
        else:
            bound._pressure_source_cache = previous
