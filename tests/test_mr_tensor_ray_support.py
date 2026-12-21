"""Conservative support must retain live geometry and reject stale fitting domains."""

import pytest
import torch

from cardioforger.imaging.mr.tensor_ray_support import PreparedRaySupport


def fixture(device="cpu"):
    origins = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=torch.float64, device=device
    )
    directions = (
        torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64, device=device).expand(3, 3).clone()
    )
    vertices = torch.tensor(
        [
            [-0.1, -0.1, 0.0],
            [0.1, -0.1, 0.0],
            [0.0, 0.1, 0.0],
            [0.9, -0.1, 0.0],
            [1.1, -0.1, 0.0],
            [1.0, 0.1, 0.0],
        ],
        dtype=torch.float64,
        device=device,
    )
    topology = torch.tensor([[0, 1, 2], [3, 4, 5]], device=device)
    support = PreparedRaySupport(
        origins,
        directions,
        vertices,
        topology,
        -1.0,
        1.0,
        maximum_radius_m=0.2,
        max_endpoint_motion_m=0.1,
        max_vertex_motion_m=0.1,
        source_identity="fixture",
        pair_budget=2,
    )
    return support, origins, directions, vertices, topology


def test_support_selects_only_possible_pairs_and_pack_preserves_live_gradient():
    support, origins, directions, vertices, _ = fixture()
    origins.requires_grad_()
    directions.requires_grad_()
    vertices.requires_grad_()
    radius = origins.new_tensor(0.05, requires_grad=True)
    o, d, tri, r = support.select(origins, directions, vertices, -1.0, 1.0, radius)
    assert support.active_rows.tolist() == [0, 1]
    assert support.element_ids.tolist() == [0, 1]
    value = o[:, 0] + d[:, 2] + tri.sum((1, 2)) + r
    enter, exit, valid = support.pack((value, value + 1, torch.ones_like(value, dtype=torch.bool)))
    assert enter.shape == (2, 1) and valid.all()
    (enter.sum() + exit.sum()).backward()
    assert origins.grad[2].eq(0).all()
    assert origins.grad[:2, 0].eq(2).all()
    assert vertices.grad.eq(2).all()
    assert radius.grad == 4


@pytest.mark.parametrize("change", ["origin", "axis", "vertex", "radius", "slab", "source", "nan"])
def test_outside_certificate_is_rejected(change):
    support, origins, directions, vertices, _ = fixture()
    lower, upper, radius, identity = -1.0, 1.0, 0.05, "fixture"
    if change == "origin":
        origins[0, 0] += 0.11
    if change == "axis":
        directions[0, 0] += 0.11
    if change == "vertex":
        vertices[0, 0] += 0.11
    if change == "radius":
        radius = 0.21
    if change == "slab":
        upper = 1.11
    if change == "source":
        identity = "other"
    if change == "nan":
        origins[0, 0] = float("nan")
    with pytest.raises(ValueError):
        support.select(
            origins, directions, vertices, lower, upper, radius, source_identity=identity
        )


@pytest.mark.parametrize("change", ["tensor", "replacement", "motion_policy", "source_policy"])
def test_mutated_support_requires_rebuild(change):
    support, origins, directions, vertices, _ = fixture()
    if change == "tensor":
        support.active_rows[0] = 2
    if change == "replacement":
        support._elements = support._elements.clone()
    if change == "motion_policy":
        support.max_vertex_motion_m = 1.0
    if change == "source_policy":
        support.source_identity = "other"
    with pytest.raises(RuntimeError, match="rebuild"):
        support.select(origins, directions, vertices, -1.0, 1.0, 0.05)


def test_reference_input_mutation_does_not_change_prepared_support():
    support, _origins, _directions, vertices, topology = fixture()
    expected = vertices.clone()
    vertices.add_(100)
    topology.zero_()
    assert torch.equal(support._vertices, expected)
    assert support._topology.tolist() == [[0, 1, 2], [3, 4, 5]]


def test_live_mutation_after_forward_is_rejected():
    support, origins, directions, vertices, _ = fixture()
    vertices.requires_grad_()
    _, _, triangles, _ = support.select(origins, directions, vertices, -1.0, 1.0, 0.05)
    loss = triangles.sum()
    with torch.no_grad():
        vertices.add_(0.001)
    with pytest.raises(RuntimeError, match="modified by an inplace"):
        loss.backward()


def test_bound_retains_a_triangle_that_enters_the_slab_later():
    origins = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64)
    directions = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    vertices = torch.tensor(
        [[0.16, -0.1, 0.0], [0.26, -0.1, 0.0], [0.16, 0.1, 0.0]], dtype=torch.float64
    )
    topology = torch.tensor([[0, 1, 2]])
    support = PreparedRaySupport(
        origins,
        directions,
        vertices,
        topology,
        -0.5,
        0.5,
        maximum_radius_m=0.05,
        max_endpoint_motion_m=0.06,
        max_vertex_motion_m=0.06,
        source_identity="moving",
    )
    assert support.pair_count == 1
    live_o = origins + origins.new_tensor([0.06, 0.0, 0.0])
    live_v = vertices - vertices.new_tensor([0.059, 0.0, 0.0])
    support.select(live_o, directions, live_v, -0.5, 0.5, 0.05)
    # The final ray is within the physical radius of the near vertical edge.
    assert abs(float(live_v[0, 0] - live_o[0, 0])) < 0.05


def test_empty_geometry_and_rays_have_finite_empty_packing():
    for nrays in (0, 2):
        o = torch.zeros((nrays, 3), dtype=torch.float64)
        d = o.clone()
        d[:, 2] = 1
        v = torch.empty((0, 3), dtype=torch.float64)
        support = PreparedRaySupport(
            o,
            d,
            v,
            torch.empty((0, 3), dtype=torch.long),
            -1.0,
            1.0,
            maximum_radius_m=0.0,
            max_endpoint_motion_m=0.0,
            max_vertex_motion_m=0.0,
            source_identity="empty",
        )
        assert support.pair_count == 0
        x = torch.empty((0, 7), dtype=torch.float64, requires_grad=True)
        result = support.pack((x, x, torch.empty_like(x, dtype=torch.bool)))
        assert result[0].shape == (0, 0)
        result[0].sum().backward()
        assert x.grad.shape == x.shape


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for prepared stream/lifetime check"
)
def test_prepared_support_consumed_on_another_cuda_stream():
    producer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        support, origins, directions, vertices, _ = fixture("cuda:0")
    consumer = torch.cuda.Stream()
    consumer.wait_stream(producer)  # live caller-owned geometry has its own dependency
    with torch.cuda.stream(consumer):
        vertices.requires_grad_()
        _, _, triangles, _ = support.select(origins, directions, vertices, -1.0, 1.0, 0.05)
        triangles.sum().backward()
    consumer.synchronize()
    assert vertices.grad.eq(1).all()
