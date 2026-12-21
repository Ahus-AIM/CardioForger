"""Ordered face packing, topology fallback and unchanged reference outputs."""

import copy

import pytest
import torch
from imaging_support import cavity_topology
from test_imaging_texture import hollow

from cardioforger.imaging.scene import nearest_packed, query_fused

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA packed nearest control")


def _equal(left, right):
    return all(
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
        for a, b in zip(left, right, strict=True)
    )


def _fixture(device):
    parts, reference = hollow(device)
    chamber = cavity_topology(parts, reference)
    vertices = torch.as_tensor(reference, dtype=torch.float64, device=device)
    points = vertices.new_tensor([[0.031, 0.035, 0.035], [0.04, 0.04, 0.04]]).repeat(65, 1)
    near = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device).repeat(len(points), 1)
    return chamber, vertices[chamber.triangles], points, near


@CUDA
def test_packing_preserves_first_encounter_ties_and_degenerate_geometry():
    chamber, triangles, points, near = _fixture("cuda:0")
    for pattern in ([0, 1, 2, 3], [3, 2, 1, 0], [0, 0, 0, 0], [0, 1, 0, 1]):
        near[:] = torch.tensor(pattern, device=near.device)
        for geometry in (triangles, torch.zeros_like(triangles)):
            expected = query_fused.nearest_incident(points, geometry, near, chamber.incident)
            actual = query_fused.nearest_incident(
                points, geometry, near, chamber.incident, topology=chamber
            )
            assert _equal(actual, expected)
    reordered = copy.copy(chamber)
    reordered.incident = chamber.incident.flip(1).contiguous()
    assert nearest_packed._certified(reordered)
    assert _equal(
        query_fused.nearest_incident(points, triangles, near, reordered.incident),
        query_fused.nearest_incident(
            points, triangles, near, reordered.incident, topology=reordered
        ),
    )


@CUDA
def test_reference_disable_out_and_changed_or_invalid_topology(monkeypatch):
    chamber, triangles, points, near = _fixture("cuda:0")
    expected = query_fused.nearest_incident(points, triangles, near, chamber.incident)
    assert nearest_packed._certified(chamber)
    changed = copy.copy(chamber)
    changed.incident = chamber.incident.clone()
    assert nearest_packed._certified(changed)
    changed.incident.copy_(changed.incident.flip(1))
    assert not nearest_packed._certified(changed)
    assert nearest_packed.try_nearest(points, triangles, near, changed.incident, changed) is None
    for kind in ("missing", "duplicate", "mapping"):
        bad = copy.copy(chamber)
        bad.incident, bad.vertices = chamber.incident.clone(), chamber.vertices.clone()
        if kind == "missing":
            bad.incident[0, 0] = -1
        elif kind == "duplicate":
            bad.incident[0, 1] = bad.incident[0, 0]
        else:
            bad.vertices[0] = bad.vertices[1]
        assert not nearest_packed._certified(bad)
        assert nearest_packed.try_nearest(points, triangles, near, bad.incident, bad) is None
        assert _equal(
            query_fused.nearest_incident(points, triangles, near, bad.incident),
            query_fused.nearest_incident(points, triangles, near, bad.incident, topology=bad),
        )
    with torch.inference_mode():
        inference = copy.copy(chamber)
        inference.local = chamber.local.clone()
        assert not nearest_packed._certified(inference)
    assert (
        nearest_packed.try_nearest(points, triangles, near, chamber.incident, chamber, out=expected)
        is None
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("explicit reference entered packed execution")

    monkeypatch.setattr(nearest_packed, "try_nearest", forbidden)
    assert _equal(
        query_fused.nearest_incident(
            points, triangles, near, chamber.incident, topology=chamber, packing=False
        ),
        expected,
    )
    outputs = tuple(torch.empty_like(value) for value in expected)
    assert _equal(
        query_fused.nearest_incident(points, triangles, near, chamber.incident, out=outputs),
        expected,
    )


class _Topology:
    pass


@CUDA
def test_shared_capacity_overflow_mixed_partial_warps_and_current_stream():
    # Four disjoint seven-face fans have 28 unique faces: the old traversal must
    # handle overflowing rows. Repeated neighbors need only one seven-face fan.
    topology = _Topology()
    local = [[v, 4 + 14 * v + 2 * k, 5 + 14 * v + 2 * k] for v in range(4) for k in range(7)]
    topology.local = torch.tensor(local, dtype=torch.int64, device="cuda:0")
    topology.vertices = torch.arange(60, device="cuda:0")
    topology.triangles = topology.vertices[topology.local]
    topology.incident = torch.full((60, 7), -1, dtype=torch.int64, device="cuda:0")
    for vertex in range(60):
        faces = torch.nonzero((topology.local == vertex).any(1)).flatten()
        topology.incident[vertex, : len(faces)] = faces
    generator = torch.Generator().manual_seed(109)
    vertices = torch.rand(60, 3, generator=generator, dtype=torch.float64).cuda()
    points = torch.rand(65, 3, generator=generator, dtype=torch.float64).cuda()
    near = torch.zeros((65, 4), dtype=torch.int64, device="cuda:0")
    near[0] = torch.arange(4, device="cuda:0")
    near[33] = near[0]
    triangles = vertices[topology.triangles]
    assert nearest_packed._certified(topology)
    expected = query_fused.nearest_incident(points, triangles, near, topology.incident)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        actual = query_fused.nearest_incident(
            points, triangles, near, topology.incident, topology=topology
        )
    stream.synchronize()
    assert _equal(actual, expected)
    attributes = nearest_packed._MODULES[0].get_function("occupancy_nearest_packed24").attributes
    assert attributes["shared_size_bytes"] == 12288
    assert attributes["local_size_bytes"] == 0


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two visible CUDA devices")
def test_packed_factory_uses_input_device_when_another_device_is_current():
    with torch.cuda.device(0):
        chamber, triangles, points, near = _fixture("cuda:1")
        expected = query_fused.nearest_incident(points, triangles, near, chamber.incident)
        actual = query_fused.nearest_incident(
            points, triangles, near, chamber.incident, topology=chamber
        )
        assert torch.cuda.current_device() == 0
        assert all(value.device == points.device for value in actual)
        assert _equal(actual, expected)
