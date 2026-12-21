"""Bounded pose prefetch with private scene state and explicit CUDA ownership."""

import copy
import dataclasses
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

from cardioforger.imaging import raster_cache, volume

_STOCK = {
    "layer.PericardiumLayer",
    "vessels.VesselLayer",
    "coronaries.CoronaryLayer",
    "texture.TextureLayer",
    "native_outlets.NativeOutletLayer",
    "shell_leaflets.AcceptedShellLayer",
}


def _workers(geo, parallel):
    p = geo.prepared
    if (
        not parallel
        or geo.device.type != "cuda"
        or geo.cache_workers == 1
        or bool(p.cache._entries)
        or len(geo.groups) < 4
        or raster_cache.rasterize_grid is not volume.rasterize_grid
        or "get" in vars(p.cache)
    ):
        return 1
    if p.scene is not None and (
        type(p.scene).__module__ != "cardioforger.imaging.scene.layer"
        or type(p.scene).__name__ != "Scene"
        or "paint" in vars(p.scene)
    ):
        return 1
    if type(p.cache) is not raster_cache.RasterCache:
        return 1
    if p.texture is not None and (
        type(p.texture).__module__ != "cardioforger.imaging.scene.texture"
        or type(p.texture).__name__ != "BoundTexture"
    ):
        return 1
    for layer in getattr(p.scene, "layers", ()):
        name = type(layer).__module__.split("imaging.scene.")[-1] + "." + type(layer).__name__
        if name not in _STOCK or "paint" in vars(layer):
            return 1
        if layer.name == "accepted_shell_leaflets":
            for frame in geo.frames:
                saved = getattr(frame, "_source_frame", None)
                if saved is None or saved[0]() is not getattr(layer.source, "record", None):
                    return 1
    keys = [
        raster_cache.raster_key(geo.frames[i], p.parts, grid, p.scene, p.texture)
        for i, _ in geo.groups
        for grid, _ in geo.slab_plan
    ]
    if len(set(keys)) != len(keys):
        return 1
    free, _ = torch.cuda.mem_get_info(geo.device)
    free = max(0, free - p.cache.budget_bytes)
    estimate = max(g.shape[0] * g.shape[1] * g.shape[2] for g, _ in geo.slab_plan) * 256
    return max(1, min(geo.cache_workers, free // max(estimate, 1)))


def _record(value, stream):
    if isinstance(value, torch.Tensor):
        value.record_stream(stream)
    elif dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            _record(getattr(value, field.name), stream)
    elif isinstance(value, tuple | list):
        for item in value:
            _record(item, stream)


def _remember(geo, job, result):
    p = geo.prepared
    p.cache.misses += 1
    p.cache.rasterisations += 1
    p.cache.paints += int(p.scene is not None)
    size = raster_cache._nbytes(result.part_id)
    if result.texture is not None:
        size += result.texture.nbytes()
    key = raster_cache.raster_key(geo.frames[job[0]], p.parts, job[2], p.scene, p.texture)
    p.cache._store(key, result, size)


def prepared_rasters(geo, *, parallel):
    """Yield original pose/slab order; only independent raster preparation overlaps.

    The first raster initializes shared static tables/modules on the caller's
    stream. Worker clones own frame-local memo tuples; immutable topology and
    seeded fields stay shared. Unknown scenes, instrumentation,
    warm raster caches and reference/CPU paths retain the sequential implementation.
    """
    jobs = [(i, slots, grid, z) for i, slots in geo.groups for grid, z in geo.slab_plan]
    workers = _workers(geo, parallel)
    geo._raster_workers_used = workers
    if workers == 1:
        for i, slots, grid, z in jobs:
            yield i, slots, grid, z, geo._raster(i, grid)
        return
    i, slots, grid, z = jobs[0]
    yield i, slots, grid, z, geo._raster(i, grid)
    p = geo.prepared
    main = torch.cuda.current_stream(geo.device)
    ready = torch.cuda.Event()
    ready.record(main)
    local, streams = threading.local(), []

    def prepare(job):
        torch.cuda.set_device(geo.device)
        if not hasattr(local, "cache"):
            local.stream = torch.cuda.Stream(geo.device)
            local.stream.wait_event(ready)
            streams.append(local.stream)
            local.cache = raster_cache.RasterCache(
                geo.device, 0, raster_backend=p.cache.raster_backend, guard_tets=p.cache.guard_tets
            )
            local.scene = copy.copy(p.scene)
            if p.scene is not None:
                local.scene.layers = tuple(copy.copy(layer) for layer in p.scene.layers)
        i, _, grid, _ = job
        with torch.cuda.stream(local.stream), torch.inference_mode(False), torch.no_grad():
            result = local.cache.get(geo.frames[i], p.parts, grid, local.scene, p.texture)
            event = torch.cuda.Event()
            event.record()
        return result, event

    executor = ThreadPoolExecutor(max_workers=workers)
    following = iter(jobs[1 + workers :])
    queue = [(job, executor.submit(prepare, job)) for job in jobs[1 : 1 + workers]]
    try:
        while queue:
            job, future = queue.pop(0)
            result, event = future.result()
            main.wait_event(event)
            _record((result.part_id, result.elements, result.texture), main)
            _remember(geo, job, result)
            upcoming = next(following, None)
            if upcoming is not None:
                queue.append((upcoming, executor.submit(prepare, upcoming)))
            yield *job, result
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        # Also protects prepared inputs when a worker raises after submitting CUDA work.
        for stream in streams:
            stream.synchronize()
