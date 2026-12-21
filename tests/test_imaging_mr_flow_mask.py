"""Exact saved-flow masks, real cache accounting and the narrow MR consumer check."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_imaging_flow import FLOW
from test_imaging_mr_extensions import BOUNDS, LAGRANGIAN, flow_frames, protocol

from cardioforger.imaging.flow import velocity_volume
from cardioforger.imaging.frames import FlowField
from cardioforger.imaging.mr.flow_mask import mask_volume
from cardioforger.imaging.raster_cache import RasterCache, flow_key, flow_mask_key
from cardioforger.imaging.renderers import MRRenderer
from cardioforger.imaging.volume import VoxelGrid

DEVICES = [
    "cpu",
    pytest.param(
        "cuda:0",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA flow mask control"),
    ),
]


def field(shape=(4, 5, 6)):
    rng = np.random.default_rng(241)
    mask = rng.random(shape) > 0.2
    velocity = rng.normal(size=(3, *shape)).astype(np.float32)
    velocity[:, ~mask] = 0
    return FlowField(20.8, velocity, mask, (-0.002, -0.003, -0.004), 0.0015, "f" * 64)


def grid(angle=0.37, offset=0):
    c, s = np.cos(angle), np.sin(angle)
    rotation = ((c, -s, 0), (s, c, 0), (0, 0, 1))
    return VoxelGrid((-0.004 + offset, -0.004, -0.004), 0.00075, (15, 17, 19), rotation)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("angle", [0, 0.37])
@pytest.mark.parametrize("offset", [0, 0.3, 1e-8, -1e-8])
def test_mask_matches_full_sampler(device, angle, offset):
    source, target = field(), grid(angle, offset)
    reference = velocity_volume(source, target, device)[1]
    candidate = mask_volume(source, target, device)
    assert candidate.dtype == torch.bool and torch.equal(candidate, reference)


@pytest.mark.parametrize("shape", [(1, 5, 6), (4, 1, 6), (4, 5, 1)])
def test_same_small_grid_error(shape):
    source, target, errors = field(shape), grid(), []
    for function in (
        lambda: velocity_volume(source, target, "cpu")[1],
        lambda: mask_volume(source, target, "cpu"),
    ):
        with pytest.raises(ValueError) as raised:
            function()
        errors.append(str(raised.value))
    assert errors == ["A flow field needs at least two cells along every axis"] * 2


def test_separate_mask_key_accounts_actual_bytes_and_recovers_full_velocity():
    frame, target = SimpleNamespace(flow=field()), grid()
    cache = RasterCache("cpu")
    mask = cache.flow_mask(frame, target)
    assert flow_key(frame, target) != flow_mask_key(frame, target)
    assert cache.flow_mask(frame, target) is mask
    assert cache.stats()["resident_bytes"] == mask.numel() * mask.element_size()
    assert cache.stats()["flow_resamples"] == 1 and cache.stats()["hits"] == 1
    velocity, full_mask = cache.velocity(frame, target)
    assert torch.equal(full_mask, mask) and velocity.shape == (3, *target.shape)
    assert cache.flow_mask(frame, target) is full_mask
    assert cache.stats()["flow_resamples"] == 2 and cache.stats()["entries"] == 2
    assert cache.stats()["resident_bytes"] == 14 * mask.numel()
    assert not cache.flow_mask(frame, grid(offset=0.3)).any()
    changed = SimpleNamespace(flow=dataclasses.replace(frame.flow, sha256="e" * 64))
    cache.flow_mask(changed, target)
    assert cache.stats()["flow_resamples"] == 4


def test_existing_full_entry_supplies_mask_without_duplicate_storage():
    cache, frame, target = RasterCache("cpu"), SimpleNamespace(flow=field()), grid()
    velocity, mask = cache.velocity(frame, target)
    before = cache.stats()
    assert cache.flow_mask(frame, target) is mask
    after = cache.stats()
    assert after["flow_resamples"] == before["flow_resamples"] == 1
    assert after["entries"] == before["entries"] == 1
    assert (
        after["resident_bytes"] == before["resident_bytes"] == velocity.numel() * 4 + mask.numel()
    )
    assert after["hits"] == before["hits"] + 1


@pytest.mark.parametrize("budget_masks", [0, 2])
def test_mask_storage_obeys_original_byte_budget_and_lru(budget_masks):
    target, source = grid(), field()
    size = int(np.prod(target.shape))
    cache = RasterCache("cpu", budget_masks * size)
    frames = [
        SimpleNamespace(flow=dataclasses.replace(source, sha256=f"{i:064d}")) for i in range(3)
    ]
    for frame in frames:
        cache.flow_mask(frame, target)
    stats = cache.stats()
    assert stats["resident_bytes"] == budget_masks * size
    assert stats["entries"] == budget_masks and stats["flow_resamples"] == 3
    assert stats["evictions"] == (1 if budget_masks else 0)
    if budget_masks:
        assert flow_mask_key(frames[0], target) not in cache._entries
        assert flow_mask_key(frames[1], target) in cache._entries
    cache.flow_mask(frames[0], target)
    assert cache.stats()["flow_resamples"] == 4


@pytest.mark.parametrize("mode", ["mask", "reference", "eulerian", "pc"])
def test_frame_consumer_uses_mask_only_in_authorized_scope(mode):
    parts, materials, frames = flow_frames((0, 0, 0), "cpu")
    changes = {"sequence": "bssfp_flow", "blood_model": "lagrangian", "lagrangian": LAGRANGIAN}
    if mode == "eulerian":
        changes = {"sequence": "bssfp_flow", "flow": FLOW}
    elif mode == "pc":
        changes.update(sequence="pc", pc={"venc_m_s": 1.0, "direction": "through_plane"})
    specification = protocol(**changes)
    renderer = MRRenderer(0.004, BOUNDS, 1, mask_only_flow=mode != "reference")
    job = renderer.start(renderer.prepare(parts, materials, specification, "cpu"), frames)

    class CountingCache(RasterCache):
        full_calls = mask_calls = 0

        def velocity(self, frame, target):
            self.full_calls += 1
            return super().velocity(frame, target)

        def flow_mask(self, frame, target):
            self.mask_calls += 1
            return super().flow_mask(frame, target)

    cache = CountingCache("cpu")
    frame_index, slots = job.groups[0]
    raster = job.raster(RasterCache("cpu", 0), frame_index)
    job.frame_work(raster, frame_index, slots, cache)
    assert cache.mask_calls == (1 if mode == "mask" else 0)
    assert cache.full_calls == (0 if mode == "mask" else 1)


@pytest.mark.parametrize("device", DEVICES)
def test_default_and_explicit_full_frame_consumers_are_exact(device):
    parts, materials, frames = flow_frames((0, 0, 0.1), device)
    specification = protocol(sequence="bssfp_flow", blood_model="lagrangian", lagrangian=LAGRANGIAN)
    results = []
    for enabled in (False, True):
        renderer = MRRenderer(0.004, None, 1, mask_only_flow=enabled)
        job = renderer.start(renderer.prepare(parts, materials, specification, device), frames)
        frame_index, slots = job.groups[0]
        cache = RasterCache(device)
        raster = job.raster(RasterCache(device, 0), frame_index)
        image = job.frame_work(raster, frame_index, slots, cache)
        results.append(
            (
                image,
                job.blood_fraction[slots[0]],
                job.blood_signal[slots[0]],
                job.blood_voxels,
                job.flow_voxels,
            )
        )
        assert job.protocol.identity() == specification.identity()
    assert all(torch.equal(a, b) for a, b in zip(*results, strict=True))
