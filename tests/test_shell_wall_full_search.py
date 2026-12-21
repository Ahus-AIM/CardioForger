"""FULL CUDA discovery must preserve current geometry and ordered candidates."""

import copy
import os

import numpy as np
import pytest
import torch

from cardioforger.components.shell_wall_contact import NativeShellWall
from cardioforger.components.shell_wall_full_search import candidate_distances
from cardioforger.valves.leaflet_wall_contact import _closest_on_triangles


def oracle(wall, x):
    query = x.double()[:, :, None]
    return torch.cat(
        [
            (query - _closest_on_triangles(query, tri[None, None])).norm(dim=-1)
            for tri in wall.positions[wall.triangles].split(256)
        ],
        -1,
    )


def fixture(device):
    vertices = [
        [-0.01, -0.01, 0],
        [0.01, -0.01, 0],
        [0.01, 0.01, 0],
        [-0.01, 0.01, 0],
        [-0.01, -0.01, -0.003],
        [0.01, -0.01, -0.003],
        [0.01, 0.01, -0.003],
        [-0.01, 0.01, -0.003],
        [0, -0.01, 0.01],
        [0, 0.01, 0.01],
    ]
    faces = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [1, 0, 8], [2, 9, 3], [8, 9, 0]]
    wall = NativeShellWall(
        vertices,
        faces,
        [True] * (len(faces) - 1) + [False],
        device=device,
        dtype=torch.float32,
        node_count=67,
        candidates=4,
        closed_boundary=False,
    )
    generator = torch.Generator(device=device).manual_seed(908)
    x = torch.randn((1, 67, 3), device=device, generator=generator, dtype=torch.float64) * 0.01
    x[0, :3] = x.new_tensor([[0, 0, 0], [0, 0, 0.0001], [-0.01, -0.01, 0]])
    return wall, x


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_full_global_matrix_ordered_ties_and_actual_moving_poses():
    wall, x = fixture("cuda")
    wall.velocities.copy_(wall.positions * 0.2 + wall.positions.new_tensor([0.03, -0.01, 0.02]))
    for _ in range(3):
        expected = oracle(wall, x)
        actual = candidate_distances(wall, x)
        path = os.environ.get("CARDIAC_FULL_SEARCH_FAILURE")
        if path and not (
            torch.allclose(actual, expected, rtol=2e-14, atol=2e-18)
            and torch.equal(
                actual.topk(5, largest=False).indices, expected.topk(5, largest=False).indices
            )
        ):
            np.savez_compressed(
                path,
                query=x.cpu().numpy(),
                positions=wall.positions.cpu().numpy(),
                velocities=wall.velocities.cpu().numpy(),
                triangles=wall.triangles.cpu().numpy(),
                reference=expected.cpu().numpy(),
                cuda=actual.cpu().numpy(),
                reference_ids=expected.topk(5, largest=False).indices.cpu().numpy(),
                cuda_ids=actual.topk(5, largest=False).indices.cpu().numpy(),
            )
        torch.testing.assert_close(actual, expected, rtol=2e-14, atol=2e-18)
        actual_ids = actual.topk(5, largest=False).indices
        expected_ids = expected.topk(5, largest=False).indices
        torch.testing.assert_close(
            actual_ids.sort(-1).values, expected_ids.sort(-1).values, rtol=0, atol=0
        )
        torch.testing.assert_close(actual_ids[..., 0], expected_ids[..., 0], rtol=0, atol=0)
        wall.positions.add_(2e-6 * wall.velocities)
        x = x + x.new_tensor([1e-7, -2e-7, 3e-7])
    assert wall.execution_backend == "reference" and wall.refresh_policy == "full"


def test_full_cuda_helper_does_not_masquerade_as_cpu_or_static_execution():
    wall, x = fixture("cpu")
    with pytest.raises(ValueError, match="CUDA query"):
        candidate_distances(wall, x)


def test_default_identity_layout_and_explicit_cpu_reference_stay_unchanged():
    wall, _ = fixture("cpu")
    assert (
        wall.full_search_backend == "reference"
        and "full_search_execution" not in wall.reference_identity
    )
    assert tuple(wall.state_dict()) == NativeShellWall._state_names
    with pytest.raises(ValueError, match="CUDA FULL"):
        wall.set_full_search_backend("cuda_fp64_full")
    assert wall.full_search_backend == "reference"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_independent_backend_preserves_moving_reference_AD_and_full_state_logic():
    reference, x = fixture("cuda")
    actual = copy.deepcopy(reference)
    actual.set_full_search_backend("cuda_fp64_full")
    assert actual.execution_backend == "reference" and actual._execution is None
    assert "full_search_execution" in actual.reference_identity
    for wall in (reference, actual):
        wall.velocities.copy_(wall.positions * 0.1 + wall.positions.new_tensor([0.02, -0.03, 0.01]))
        wall.positions.requires_grad_(True)
    for _ in range(2):
        for wall in (reference, actual):
            wall.update_candidates(x)
        # Retained non-nearest slot order is diagnostic, not an invented acceptance rule. Set,
        # actual FP32 nearest feature and original checks below retain the physical/certificate
        # semantics.
        assert torch.equal(reference.candidates.sort(-1).values, actual.candidates.sort(-1).values)
        assert torch.equal(reference._pairs(x.float())[2], actual._pairs(x.float())[2])
        assert torch.equal(reference.start_inside, actual.start_inside)
        torch.testing.assert_close(reference.margin, actual.margin, rtol=2e-14, atol=2e-18)
        torch.testing.assert_close(
            reference.start_distance, actual.start_distance, rtol=2e-14, atol=2e-18
        )
        assert torch.equal(reference.path_bound, actual.path_bound)
        outputs = []
        for wall in (reference, actual):
            y = x.float().requires_grad_(True)
            energy = wall.energy(
                y,
                y.new_full((67,), 1e-6),
                y.new_full((67,), 0.0004),
                torch.zeros(67, device=x.device, dtype=torch.bool),
                2e9,
            )
            gradients = torch.autograd.grad(energy, (y, wall.positions))
            outputs.append((energy.detach(), *(v.detach() for v in gradients)))
        for left, right in zip(*outputs, strict=True):
            torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)
        old = x.clone()
        x = x + x.new_tensor([1e-7, -2e-7, 3e-7])
        with torch.no_grad():
            for wall in (reference, actual):
                wall.advance(old, x, 2e-6)
    assert torch.equal(reference.positions, actual.positions)
    assert bool(reference.candidate_coverage()) == bool(actual.candidate_coverage())
    with pytest.raises(ValueError, match="reference force backend"):
        actual.set_execution_backend("static_closest")
    actual._execution_captured = True
    with pytest.raises(ValueError, match="before graph capture"):
        actual.set_full_search_backend("reference")
