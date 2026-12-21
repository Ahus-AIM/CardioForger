"""Raster cache, region-of-interest bounds, the shared frame pass, explicit-bounds identity."""

import dataclasses
import json
import math

import numpy as np
import pytest
import torch
from test_imaging_ct import acquisition
from test_imaging_flow import FLOW, field
from test_imaging_mr import BOUNDS, make_protocol, mr_set, phantom

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging import roi
from cardioforger.imaging.ct import noise, projector
from cardioforger.imaging.ct.acquisition import hu_to_mu_per_m
from cardioforger.imaging.materials import (
    CTMaterials,
    MaterialSet,
    default_config_path,
)
from cardioforger.imaging.mr import kspace
from cardioforger.imaging.mr import slice as mr_slice
from cardioforger.imaging.mr.protocol import MRPlane
from cardioforger.imaging.raster_cache import RasterCache
from cardioforger.imaging.renderers import CTRenderer, MRRenderer
from cardioforger.imaging.volume import VoxelGrid, rasterize

SPACING = 0.002
GRID = VoxelGrid.from_bounds(BOUNDS, SPACING)


def raster_bytes(grid=GRID):
    return int(np.prod(grid.shape)) * 4


def test_cache_hits_misses_and_shared_objects():
    parts, _, frames = phantom([0.0, 0.001], "cpu")
    cache = RasterCache("cpu", 10 * raster_bytes())
    first = cache.get(frames[0], parts, GRID)
    assert cache.get(frames[0], parts, GRID) is first
    cache.get(frames[1], parts, GRID)
    stats = cache.stats()
    assert (stats["hits"], stats["misses"], stats["evictions"]) == (1, 2, 0)
    assert stats["rasterisations"] == 2 and stats["resident_bytes"] == 2 * raster_bytes()
    direct = rasterize(frames[0], parts, SPACING, BOUNDS, "cpu")
    assert torch.equal(first.part_id, direct.part_id)


def test_cache_key_separates_bounds_wall_bands_and_frames():
    parts, _, frames = phantom([0.0], "cpu")
    cache = RasterCache("cpu", 100 * raster_bytes())
    cache.get(frames[0], parts, GRID)
    shifted = VoxelGrid.from_bounds(((-0.03, -0.03, -0.03), (0.03, 0.03, 0.034)), SPACING)
    finer = VoxelGrid.from_bounds(BOUNDS, SPACING / 2)
    moved_origin = VoxelGrid((GRID.origin_m[0] - SPACING, *GRID.origin_m[1:]), SPACING, GRID.shape)
    banded = dataclasses.replace(parts, wall_band_m={**parts.wall_band_m, 34: 0.0123})
    other_frame = dataclasses.replace(frames[0], source_identity="b" * 64)
    for grid, pts, frame in (
        (shifted, parts, frames[0]),
        (finer, parts, frames[0]),
        (moved_origin, parts, frames[0]),
        (GRID, banded, frames[0]),
        (GRID, parts, other_frame),
    ):
        cache.get(frame, pts, grid)
    assert cache.stats()["hits"] == 0 and cache.stats()["rasterisations"] == 6
    # the band order in the dict does not matter
    reordered = dataclasses.replace(banded, wall_band_m=dict(reversed(banded.wall_band_m.items())))
    cache.get(frames[0], reordered, GRID)
    assert cache.stats()["hits"] == 1


def test_cache_evicts_least_recently_used_by_bytes():
    parts, _, frames = phantom([0.0, 0.001, 0.002], "cpu")
    cache = RasterCache("cpu", 2 * raster_bytes())
    cache.get(frames[0], parts, GRID)
    cache.get(frames[1], parts, GRID)
    cache.get(frames[0], parts, GRID)  # frame 1 is now the least recently used
    cache.get(frames[2], parts, GRID)
    stats = cache.stats()
    assert stats["evictions"] == 1 and stats["resident_bytes"] == 2 * raster_bytes()
    cache.get(frames[0], parts, GRID)
    assert cache.stats()["hits"] == 2
    cache.get(frames[1], parts, GRID)  # was evicted
    assert cache.stats()["rasterisations"] == 4
    tiny = RasterCache("cpu", raster_bytes() - 1)
    tiny.get(frames[0], parts, GRID)
    assert tiny.stats()["resident_bytes"] == 0 and tiny.stats()["entries"] == 0


def test_flow_velocity_is_cached_per_frame_and_grid(tmp_path):
    _, _, frames = phantom([0.0], "cpu")
    flow = field(tmp_path, np.ones((3, 4, 4, 4), np.float32), origin=(-0.02,) * 3, spacing=0.01)
    frame = dataclasses.replace(frames[0], flow=flow)
    cache = RasterCache("cpu", 10 * raster_bytes())
    first = cache.velocity(frame, GRID)
    assert cache.velocity(frame, GRID)[0] is first[0]
    cache.velocity(frame, VoxelGrid.from_bounds(BOUNDS, 0.003))
    assert cache.stats()["flow_resamples"] == 2 and cache.stats()["hits"] == 1


def test_slab_bounds_contain_every_slab_corner_and_sample():
    plane = MRPlane(center_m=(0.01, -0.02, 0.03), normal=(1, 2, 3), readout_axis=(2, -1, 0))
    fov, thickness, margin, spacing = (0.3, 0.24), 0.008, 0.004, 0.001
    low, high = roi.bounds_for_slab(plane, fov, thickness, margin, spacing)
    corners = roi.slab_corners(plane, fov, thickness)
    assert (corners.min(0) - margin >= np.array(low) - 1e-12).all()
    assert (corners.max(0) + margin <= np.array(high) + 1e-12).all()
    for value in (*low, *high):
        assert abs(value / spacing - round(value / spacing)) < 1e-6  # on the absolute lattice
    proto = make_protocol(fov_m=list(fov), slice_thickness_m=thickness)
    points = mr_slice.slab_points(GRID, plane, proto, "cpu").reshape(-1, 3).numpy()
    assert (points >= np.array(low)).all() and (points <= np.array(high)).all()
    # tight: no more than margin plus one voxel of slack on every side
    assert (corners.min(0) - np.array(low) < margin + spacing).all()
    with pytest.raises(ValueError):
        roi.bounds_for_slab(plane, fov, thickness, -1.0, spacing)


def test_cone_beam_bounds_contain_the_field_of_view():
    acq = acquisition(isocenter_m=(0.01, -0.02, 0.03))
    radius, half_height = roi.cone_beam_cylinder(acq)
    # the detector-edge ray at angle 0 passes the isocenter at exactly this radius
    source, centre, u_axis, _ = projector.source_geometry(acq, 0.0, "cpu")
    edge = centre + u_axis * acq.detector_cols * acq.detector_pitch_m[0] / 2
    ray = (edge - source) / (edge - source).norm()
    iso = torch.tensor(acq.isocenter_m, dtype=torch.float64)
    miss = ((iso - source) - ((iso - source) @ ray) * ray).norm()
    assert float(miss) == pytest.approx(radius, rel=1e-9)
    assert half_height == pytest.approx(
        acq.detector_rows
        * acq.detector_pitch_m[1]
        / 2
        * acq.source_to_isocenter_m
        / acq.source_to_detector_m
    )
    low, high = roi.bounds_for_cone_beam(acq, 0.003, 0.002)
    angles = np.linspace(0, 2 * math.pi, 73)
    ring = np.stack([radius * np.cos(angles), radius * np.sin(angles)], 1) + acq.isocenter_m[:2]
    for z in (-half_height, half_height):
        points = np.column_stack([ring, np.full(len(ring), acq.isocenter_m[2] + z)])
        assert (points >= np.array(low)).all() and (points <= np.array(high)).all()


def ct_materials():
    roles, _ = mr_set()
    ct = CTMaterials.from_dict(
        json.loads(default_config_path("ct_materials_default.json").read_text())
    )
    return MaterialSet(roles, ct)


def small_acquisition(**changes):
    values = {
        "detector_rows": 6,
        "detector_cols": 16,
        "detector_pitch_m": (0.006, 0.006),
        "projections": 8,
        "rotation_time_s": 0.032,
        "photons_per_ray": 1e6,
        "noise": True,
    }
    values.update(changes)
    return acquisition(**values)


def test_explicit_bounds_outputs_are_bit_identical_to_the_direct_pipeline():
    parts, materials, frames = phantom([0.001 * k for k in range(9)], "cpu")
    proto = make_protocol(noise_relative=0.05)
    renderer = MRRenderer(SPACING, BOUNDS, seed=3)
    prepared = renderer.prepare(parts, materials, proto, "cpu")
    result = renderer.render(prepared, frames)
    table, background, reference = renderer._signal_table(prepared)
    images = []
    for index in np.unique(result.frame_index):
        raster = rasterize(frames[index], parts, SPACING, BOUNDS, "cpu")
        volume = raster.property_volume(table, background)
        images.append(mr_slice.sample_slab(volume, prepared.grid, proto.plane, proto, "cpu"))
    position = np.searchsorted(np.unique(result.frame_index), result.frame_index)
    k = kspace.assemble(torch.stack(images), position, proto)
    k = kspace.add_noise(k, proto.noise_relative * reference, 3)
    assert torch.equal(result.kspace, k) and torch.equal(result.cine, kspace.reconstruct(k))
    assert result.metadata()["grid"]["bounds_source"] == "explicit"
    assert result.metadata()["grid"]["bounds_m"] == [list(b) for b in BOUNDS]
    # warm cache, zero budget and an external cache give the same bits
    warm = renderer.render(prepared, frames)
    assert torch.equal(warm.kspace, result.kspace)
    assert prepared.cache.stats()["rasterisations"] == len(images)
    cold = MRRenderer(SPACING, BOUNDS, seed=3, raster_cache_bytes=0)
    assert torch.equal(cold.render(cold.prepare(parts, materials, proto, "cpu"), frames).kspace, k)


def test_ct_explicit_bounds_match_direct_projection():
    parts, _, frames = phantom([0.001 * k for k in range(9)], "cpu")
    materials = ct_materials()
    acq = small_acquisition()
    renderer = CTRenderer(SPACING, BOUNDS, seed=4)
    prepared = renderer.prepare(parts, materials, acq, "cpu")
    result = renderer.render(prepared, frames)
    properties, assignment = materials.properties, materials.assignment
    ids = mesh_parts.part_ids()
    reference = torch.zeros_like(result.line_integrals)
    for index in range(acq.projections):
        frame = frames[result.frame_index[index]]
        hu = properties.hu_by_part(assignment, frame.time_s)
        table = {ids[n]: hu_to_mu_per_m(v, acq.kvp) for n, v in hu.items()}
        background = hu_to_mu_per_m(properties.roles["surround_unknown"].hu, acq.kvp)
        volume = rasterize(frame, parts, SPACING, BOUNDS, "cpu").property_volume(table, background)
        reference[index] = projector.project(
            volume, prepared.grid, acq, float(acq.angles_rad[index])
        )
    assert torch.equal(result.line_integrals, reference)
    assert torch.equal(result.projections, noise.add_poisson_noise(reference, 1e6, 4))
    assert result.metadata()["grid"]["bounds_source"] == "explicit"


def test_derived_slab_bounds_shrink_the_grid_and_keep_the_image():
    parts, materials, frames = phantom([0.0] * 9, "cpu")
    proto = make_protocol(fov_m=[0.03, 0.03], noise_relative=0.0)
    big = MRRenderer(SPACING, BOUNDS, seed=1)
    big_result = big.render(big.prepare(parts, materials, proto, "cpu"), frames)
    derived = MRRenderer(SPACING, None, seed=1)
    prepared = derived.prepare(parts, materials, proto, "cpu")
    assert prepared.grid is None
    result = derived.render(prepared, frames)
    grid = result.metadata()["grid"]
    assert grid["bounds_source"] == "derived" and result.grid.shape[2] < big_result.grid.shape[2]
    assert np.prod(result.grid.shape) < np.prod(big_result.grid.shape)
    assert torch.allclose(result.cine, big_result.cine, rtol=1e-5, atol=1e-6)
    assert grid["bounds_m"][0] == list(result.grid.origin_m) and grid["roi_margin_m"] > 0


def test_derived_cone_beam_bounds_render_and_record_source():
    parts, _, frames = phantom([0.001 * k for k in range(9)], "cpu")
    acq = small_acquisition(noise=False)
    renderer = CTRenderer(0.004, None, seed=1, margin_m=0.008)
    prepared = renderer.prepare(parts, ct_materials(), acq, "cpu")
    low, high = roi.bounds_for_cone_beam(acq, 0.008, 0.004)
    assert prepared.grid == VoxelGrid.from_bounds((low, high), 0.004)
    result = renderer.render(prepared, frames)
    meta = result.metadata()["grid"]
    assert meta["bounds_source"] == "derived" and meta["roi_margin_m"] == 0.008
    assert result.reconstruction_hu.shape == prepared.grid.shape


def test_flow_resampling_is_cached_and_does_not_change_the_image(tmp_path):
    parts, materials, frames = phantom([0.001 * k for k in range(9)], "cpu")
    proto = make_protocol(sequence="bssfp_flow", flow=FLOW, noise_relative=0.0)
    flowed = []
    for k, frame in enumerate(frames):
        faces = np.full((3, 4, 4, 4), 0.1 * (k + 1), np.float32)
        flowed.append(
            dataclasses.replace(
                frame, flow=field(tmp_path, faces, origin=(-0.02,) * 3, spacing=0.01, time_s=0.0)
            )
        )
    renderer = MRRenderer(SPACING, BOUNDS, seed=1)
    prepared = renderer.prepare(parts, materials, proto, "cpu")
    first = renderer.render(prepared, flowed)
    again = renderer.render(prepared, flowed)
    assert torch.equal(first.kspace, again.kspace)
    stats = prepared.cache.stats()
    assert stats["flow_resamples"] == len(np.unique(first.frame_index))
    assert stats["hits"] >= 2 * len(np.unique(first.frame_index))
    uncached = MRRenderer(SPACING, BOUNDS, seed=1, raster_cache_bytes=0)
    out = uncached.render(uncached.prepare(parts, materials, proto, "cpu"), flowed)
    assert torch.equal(out.kspace, first.kspace)


def test_cache_tracked_elements_retained_and_accounted():
    parts, _, frames = phantom([0.0], "cpu")
    cache = RasterCache("cpu", track_element_labels=(30, 31, 32, 33))
    value = cache.get(frames[0], parts, GRID)
    assert value.elements is not None
    expected = raster_bytes() + sum(t.numel() * t.element_size() for t in value.elements)
    assert cache.resident_bytes == expected
    assert cache.get(frames[0], parts, GRID) is value
    from cardioforger.imaging.raster_cache import raster_key

    assert raster_key(frames[0], parts, GRID) != raster_key(
        frames[0], parts, GRID, track_element_labels=(30,)
    )


def test_cache_retains_requested_elements_with_texture(monkeypatch):
    from types import SimpleNamespace

    import cardioforger.imaging.raster_cache as module

    parts, _, frames = phantom([0.0], "cpu")
    captured = []
    original = module.rasterize_grid

    def raster(*args, **kwargs):
        captured.append(kwargs["element_labels"])
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "rasterize_grid", raster)
    texture = SimpleNamespace(
        mesh_labels=(31, 34),
        identity="texture",
        voxel_fields=lambda *args: SimpleNamespace(nbytes=lambda: 7),
    )
    cache = RasterCache("cpu", track_element_labels=(30, 31))
    value = cache.get(frames[0], parts, GRID, texture=texture)
    assert captured == [(30, 31, 34)]
    assert value.elements is not None
    assert cache.resident_bytes == raster_bytes() + 7 + sum(
        t.numel() * t.element_size() for t in value.elements
    )
