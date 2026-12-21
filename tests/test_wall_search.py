"""The optional CUDA correspondence kernel preserves the exact FP64 contact law."""

import os

import pytest
import torch

from cardioforger.valves.leaflet_wall_contact import _closest_on_triangles
from cardioforger.valves.wall_search import (
    active_wall_faces_cuda,
    nearest_wall_face_cuda,
)


def test_cuda_search_rejects_silent_cpu_or_precision_conversion():
    with pytest.raises(ValueError, match="float64"):
        nearest_wall_face_cuda(
            torch.zeros((1, 3), dtype=torch.float64), torch.zeros((1, 3, 3), dtype=torch.float64)
        )
    with pytest.raises(ValueError, match="float64"):
        active_wall_faces_cuda(
            torch.zeros((1, 3), dtype=torch.float64),
            torch.zeros((1, 3, 3), dtype=torch.float64),
            onset=0.01,
            capacity=4,
        )


@pytest.mark.skipif(
    os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1",
    reason="Explicit all-active-pair CUDA qualification requires ECHO_VALVE_CUDA_TESTS=1",
)
def test_cuda_active_pairs_preserve_all_counts_overflow_order_vmap_and_graph():
    if not torch.cuda.is_available():
        pytest.fail("Explicit CUDA qualification requested but CUDA unavailable")
    generator = torch.Generator().manual_seed(893)
    points = torch.randn((19, 3), generator=generator, dtype=torch.float64).cuda(0) * 0.01
    wall = torch.randn((41, 3, 3), generator=generator, dtype=torch.float64).cuda(0) * 0.01
    onset, capacity = 0.008, 3

    def oracle(query, boundary):
        foot = _closest_on_triangles(query[:, None], boundary[None])
        distance = (query[:, None] - foot).square().sum(-1)
        active = distance < onset**2
        expected = torch.full((len(query), capacity + 2), -1, device=query.device, dtype=torch.long)
        for row in range(len(query)):
            selected = torch.where(active[row])[0][:capacity]
            expected[row, : len(selected)] = selected
        expected[:, capacity], expected[:, capacity + 1] = active.sum(-1), distance.argmin(-1)
        return expected

    expected = oracle(points, wall)
    assert (expected[:, capacity] > capacity).any()  # Overflow count is retained.
    actual = active_wall_faces_cuda(points, wall, onset=onset, capacity=capacity)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    batches = torch.stack((points, points + 0.002))
    mapped = torch.vmap(lambda q: active_wall_faces_cuda(q, wall, onset=onset, capacity=capacity))(
        batches
    )
    torch.testing.assert_close(mapped[1], oracle(batches[1], wall), atol=0, rtol=0)
    walls = torch.stack((wall, wall + 0.001))
    moved = torch.vmap(lambda w: active_wall_faces_cuda(points, w, onset=onset, capacity=capacity))(
        walls
    )
    torch.testing.assert_close(moved[1], oracle(points, walls[1]), atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = active_wall_faces_cuda(points, wall, onset=onset, capacity=capacity)
    points.add_(0.001)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, oracle(points, wall), atol=0, rtol=0)


@pytest.mark.skipif(
    os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1",
    reason="Explicit CUDA search qualification requires ECHO_VALVE_CUDA_TESTS=1",
)
def test_cuda_search_matches_exact_reference_and_vmap():
    if not torch.cuda.is_available():
        pytest.fail("Explicit CUDA qualification requested but CUDA unavailable")
    generator = torch.Generator().manual_seed(762)
    points = torch.randn((19, 3), generator=generator, dtype=torch.float64) * 0.01
    wall = torch.randn((41, 3, 3), generator=generator, dtype=torch.float64) * 0.01
    foot = _closest_on_triangles(points[:, None], wall[None])
    expected = (points[:, None] - foot).square().sum(-1).argmin(-1)
    actual = nearest_wall_face_cuda(points.cuda(0), wall.cuda(0))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    batches = torch.stack((points, points + 0.002)).cuda(0)
    mapped = torch.vmap(lambda p: nearest_wall_face_cuda(p, wall.cuda(0)))(batches)
    for batch in range(2):
        reference = _closest_on_triangles(batches[batch, :, None], wall.cuda(0)[None])
        target = (batches[batch, :, None] - reference).square().sum(-1).argmin(-1)
        torch.testing.assert_close(mapped[batch], target, rtol=0, atol=0)


@pytest.mark.skipif(
    os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1",
    reason="Explicit CUDA search derivative qualification requires ECHO_VALVE_CUDA_TESTS=1",
)
def test_cuda_search_keeps_contact_energy_gradient_hessian():
    from test_leaflet_wall_contact import contact_fixture

    from cardioforger.valves.leaflet_wall_contact import LeafletWallContact

    if not torch.cuda.is_available():
        pytest.fail("Explicit CUDA qualification requested but CUDA unavailable")
    geometry, _, points, source = contact_fixture()
    points, source = points.cuda(0), source.cuda(0)
    results = []
    for backend in ("reference", "cuda"):
        contact = LeafletWallContact(
            geometry,
            young_modulus_pa=2e6,
            device="cuda:0",
            dtype=torch.float64,
            search_backend=backend,
        )
        direction = torch.zeros_like(points)
        direction[:, 2] = 1

        def energy(z, contact=contact, direction=direction):
            return contact.energy(points + z * direction, source)

        z = points.new_zeros(())
        results.append(
            torch.stack((energy(z), torch.func.grad(energy)(z), torch.func.hessian(energy)(z)))
        )
    torch.testing.assert_close(results[1], results[0], rtol=1e-11, atol=1e-12)
