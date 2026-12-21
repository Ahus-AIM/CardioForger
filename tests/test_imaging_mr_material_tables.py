"""Acquisition-owned MR lookups preserve scalar bits and live parameter response."""

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from imaging_support import cube_mesh, devices, make_frame, make_parts
from test_imaging_mr import BOUNDS, make_protocol, mr_set

from cardioforger.imaging.mr.material_tables import AcquisitionTables
from cardioforger.imaging.renderers import MRJob, MRRenderer
from cardioforger.imaging.volume import RasterVolume, VoxelGrid


def raster(ids, device):
    part = torch.tensor(ids, dtype=torch.int32, device=device).reshape(1, 1, -1)
    grid = VoxelGrid((0, 0, 0), 0.001, tuple(part.shape))
    return RasterVolume(part, grid, 0.0, "lookup-control", {})


def same_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    integer = torch.int32 if actual.dtype == torch.float32 else torch.int64
    assert torch.equal(actual.contiguous().view(integer), expected.contiguous().view(integer))


@pytest.mark.parametrize("device", devices())
def test_signal_table_bits_mutation_size_and_missing_properties(device):
    r = raster([0, 1, 2, 3, 1], device)
    values = {1: -0.0, 2: 1 + 2**-24, 3: 2**-149}
    cached, reference = AcquisitionTables(), AcquisitionTables(enabled=False)
    for value in (-0.0, 0.0, 1 + 3 * 2**-24, 2**-126):
        values[1] = value
        same_bits(cached.signal_volume(r, values, 0.125), reference.signal_volume(r, values, 0.125))
    # A new maximum ID enlarges the table; removing its property must still fail.
    changed = raster([0, 2, 19], device)
    for lookup in (cached, reference):
        with pytest.raises(ValueError, match=r"lacking values: \[19\]"):
            lookup.signal_volume(changed, values, 0.125)
    values[19] = -0.5
    same_bits(
        cached.signal_volume(changed, values, -0.125),
        reference.signal_volume(changed, values, -0.125),
    )
    same_bits(cached.signal_volume(r, values, 0.25), reference.signal_volume(r, values, 0.25))
    assert len(cached._entries) == 1


@pytest.mark.parametrize("device", devices())
def test_parameter_cache_tracks_mapping_values_size_device_and_dtype(device):
    _, materials = mr_set()
    assignment = SimpleNamespace(
        parts={"a": SimpleNamespace(role="blood"), "b": SimpleNamespace(role="myocardium")}
    )
    roles = dict(materials.properties.roles)
    ids = {"a": 1, "b": 2}
    cached, reference = AcquisitionTables(), AcquisitionTables(enabled=False)

    def check(size, target):
        got = cached.parameters(ids, assignment, roles, size, target)
        want = reference.parameters(ids, assignment, roles, size, target)
        for x, y in zip(got, want, strict=True):
            same_bits(x, y)
            assert x.dtype == torch.float64 and x.device == y.device
        return got

    before = check(4, device)
    roles["blood"] = dataclasses.replace(
        roles["blood"], pd_relative=0.6712345678901234, t1_ms=1234.56789012345
    )
    after = check(4, device)
    assert not torch.equal(before[0], after[0]) and not torch.equal(before[1], after[1])
    assignment.parts["a"] = SimpleNamespace(role="fat")
    check(4, device)
    ids["a"] = 3
    check(8, device)
    check(8, "cpu")
    # The other lookup uses float32 and must never reuse a float64 parameter table.
    cached.signal_volume(raster([0, 1], device), {1: 0.3}, 0.1)
    assert len(cached._entries) == 2


@pytest.mark.parametrize("device", devices())
def test_live_tensor_scalar_uses_reference_and_keeps_autograd(device):
    value = torch.tensor(0.25, dtype=torch.float64, device=device, requires_grad=True)
    r = raster([0, 1, 1], device)
    cached = AcquisitionTables()
    actual = cached.signal_volume(r, {1: value}, 0.0)
    expected = r.property_volume({1: value}, 0.0)
    same_bits(actual, expected)
    actual.sum().backward()
    assert float(value.grad) == 2
    assert not cached._entries


@pytest.mark.parametrize("device", devices())
def test_textured_parameters_keep_live_factors_and_role_response(device):
    _, materials = mr_set()
    roles = dict(materials.properties.roles)
    assignment = SimpleNamespace(
        parts={"a": SimpleNamespace(role="blood"), "b": SimpleNamespace(role="myocardium")}
    )
    deltas = {
        q: torch.tensor([0.25, -2.0, -0.125], dtype=torch.float32, device=device)
        for q in ("mr_pd", "mr_t1", "mr_t2")
    }
    texture = SimpleNamespace(delta=lambda voxels, quantity: deltas[quantity])
    prepared = SimpleNamespace(
        materials=SimpleNamespace(properties=SimpleNamespace(roles=roles), assignment=assignment),
        texture=texture,
    )
    common = dict(prepared=prepared, ids={"a": 1, "b": 2}, id_count=4, device=device)
    jobs = [
        SimpleNamespace(**common, material_tables=AcquisitionTables(enabled=enabled))
        for enabled in (True, False)
    ]
    r = SimpleNamespace(
        texture=SimpleNamespace(part_id=torch.tensor([1, 2, 1], dtype=torch.int32, device=device))
    )
    for change in range(3):
        if change == 1:
            deltas["mr_pd"] = deltas["mr_pd"] + 0.0625
        if change == 2:
            roles["blood"] = dataclasses.replace(roles["blood"], t1_ms=1111.125)
            assignment.parts["b"] = SimpleNamespace(role="fat")
        got, want = [MRJob.textured_parameters(job, r) for job in jobs]
        for x, y in zip(got, want, strict=True):
            same_bits(x, y)


@pytest.mark.parametrize("device", devices())
def test_renderer_lookup_reference_option_keeps_outputs_and_new_acquisition(device):
    roles, materials = mr_set()
    points, cells, _ = cube_mesh(1, 0.01, origin=(-0.005,) * 3)
    parts, positions = make_parts(
        points, cells, [30] * len(cells), wall_band_m=roles.wall_bands_m(), device=device
    )
    frames = [make_frame(positions, float(t)) for t in (0.0, 0.016, 0.032)]
    protocol = make_protocol()
    results, jobs = [], []
    for enabled in (True, False):
        renderer = MRRenderer(0.004, BOUNDS, 7, cache_material_tables=enabled)
        prepared = renderer.prepare(parts, materials, protocol, device)
        job = renderer.start(prepared, frames)
        jobs.append(job)
        results.append(renderer.render(prepared, frames))
    assert jobs[0].material_tables is not jobs[1].material_tables
    same_bits(results[0].cine, results[1].cine)
    assert torch.equal(results[0].kspace, results[1].kspace)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA lookup stream lifetime control")
def test_parameter_cache_handoff_and_invalidation_keep_pending_stream_reads():
    _, materials = mr_set()
    roles = dict(materials.properties.roles)
    assignment = SimpleNamespace(parts={"a": SimpleNamespace(role="blood")})
    ids, size = {"a": 1}, 16384
    cached = AcquisitionTables()
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        # The blocking CPU->device population must finish even behind pending
        # producer work; no caller fence precedes the consumer's cache hit.
        torch.cuda._sleep(20_000_000)
        tables = cached.parameters(ids, assignment, roles, size, "cuda:0")
    del tables
    expected = roles["blood"].pd_relative
    with torch.cuda.stream(consumer):
        tables = cached.parameters(ids, assignment, roles, size, "cuda:0")
        torch.cuda._sleep(20_000_000)
        index = torch.ones(4096, dtype=torch.int64, device="cuda:0")
        sampled = tables[0][index]
    del tables
    with torch.cuda.stream(producer):
        roles["blood"] = dataclasses.replace(roles["blood"], pd_relative=0.5 * expected)
        changed = cached.parameters(ids, assignment, roles, size, "cuda:0")
        # Reuse-sized storage must not overwrite a pending read on the consumer.
        churn = torch.full((3, size), -123.0, dtype=torch.float64, device="cuda:0")
    producer.synchronize()
    consumer.synchronize()
    assert torch.equal(sampled, torch.full_like(sampled, expected))
    assert float(changed[0][1]) == 0.5 * expected
    assert float(churn[0, 0]) == -123.0
