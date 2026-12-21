"""Unknown/custom painting contracts never move onto prefetch worker threads."""

import threading
from types import SimpleNamespace

import pytest
import torch

from cardioforger.imaging.ct.cache_rasters import prepared_rasters
from cardioforger.imaging.raster_cache import RasterCache


@pytest.mark.parametrize("custom", ["scene", "texture"])
def test_custom_inputs_keep_original_sequential_call_contract(custom):
    owner = threading.get_ident()
    order = []
    cache = RasterCache("cuda:0", 0)
    prepared = SimpleNamespace(cache=cache, scene=None, texture=None)
    setattr(prepared, custom, SimpleNamespace(layers=()))
    grids = (object(), object())
    geo = SimpleNamespace(
        prepared=prepared,
        device=torch.device("cuda:0"),
        cache_workers=4,
        groups=[(i, (i,)) for i in range(4)],
        slab_plan=[(grid, z) for z, grid in enumerate(grids)],
    )

    def raster(index, grid):
        assert threading.get_ident() == owner
        order.append((index, grid))
        return (index, grid)

    geo._raster = raster
    result = list(prepared_rasters(geo, parallel=True))
    assert geo._raster_workers_used == 1
    assert order == [(i, grid) for i in range(4) for grid in grids]
    assert [(row[0], row[2]) for row in result] == order
    assert cache.rasterisations == 0


def test_prefetch_preserves_original_lru_bytes_order_and_counters(monkeypatch):
    from cardioforger.imaging import raster_cache
    from cardioforger.imaging.ct.cache_rasters import _remember
    from cardioforger.imaging.volume import RasterVolume, VoxelGrid

    grid = VoxelGrid((0.0, 0.0, 0.0), 0.001, (2, 2, 2))
    frames = [SimpleNamespace(source_identity=str(i), time_s=float(i)) for i in range(4)]
    parts = SimpleNamespace(wall_band_m={}, mesh_identity="mesh")
    reference, candidate = RasterCache("cpu", 64), RasterCache("cpu", 64)

    def raster(frame, *args, **kwargs):
        return RasterVolume(
            torch.full(grid.shape, int(frame.time_s), dtype=torch.int32),
            grid,
            frame.time_s,
            frame.source_identity,
            {},
        )

    monkeypatch.setattr(raster_cache, "rasterize_grid", raster)
    prepared = SimpleNamespace(cache=candidate, scene=None, texture=None, parts=parts)
    geo = SimpleNamespace(prepared=prepared, frames=frames)
    for i, frame in enumerate(frames):
        reference.get(frame, parts, grid)
        _remember(geo, (i, (i,), grid, None), raster(frame))
        assert candidate.stats() == reference.stats()
        assert tuple(candidate._entries) == tuple(reference._entries)
        for key in candidate._entries:
            assert torch.equal(
                candidate._entries[key][0].part_id, reference._entries[key][0].part_id
            )
        assert candidate.resident_bytes <= candidate.budget_bytes
