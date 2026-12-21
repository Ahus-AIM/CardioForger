"""Selective discovery is a separate, serialized, static execution policy."""

import copy

import numpy as np
import pytest
import torch

from cardioforger.components.shell_wall_contact import (
    NativeShellWall,
    NativeWallCoverageError,
)


def state_equal(a, b):
    if isinstance(a, torch.Tensor):
        return (
            isinstance(b, torch.Tensor)
            and a.dtype == b.dtype
            and a.shape == b.shape
            and torch.equal(
                a.contiguous().reshape(-1).view(torch.uint8),
                b.contiguous().reshape(-1).view(torch.uint8),
            )
        )
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(state_equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(state_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def fixture(device="cpu", *, selected=True, dtype=torch.float64, tied=False):
    base = np.array([[0.0, 0, 0], [0.002, 0, 0], [0, 0.002, 0]])
    levels = (0, -0.001, -0.001, -0.005) if tied else (0, -0.001, -0.003, -0.005)
    vertices = np.vstack([base + np.array([0, 0, z]) for z in levels])
    wall = NativeShellWall(
        vertices,
        np.arange(12).reshape(4, 3),
        np.ones(4, bool),
        device=device,
        dtype=dtype,
        node_count=2,
        candidates=3 if tied else 2,
        closed_boundary=False,
        refresh_policy="static_certified" if selected else "full",
    )
    if not selected:
        wall.set_execution_backend("static_closest_cached")
    wall.active_nodes.copy_(torch.tensor([True, False], device=device))
    wall.half_thickness.fill_(0.0002)
    x = torch.tensor(
        [[[0.0003, 0.0004, 0.0001], [0.0004, 0.0003, 0.0001]]], device=device, dtype=torch.float64
    )
    return wall, x


def force(wall, x):
    q = x.detach().to(wall.dtype).requires_grad_(True)
    count = q.shape[1]
    energy = wall.energy(
        q,
        q.new_full((count,), 1e-6),
        q.new_full((count,), 0.0004),
        ~wall.active_nodes,
        2e9,
    )
    return energy.detach(), torch.autograd.grad(energy, q)[0].detach()


def test_full_default_state_layout_and_identity_are_unchanged():
    wall, _ = fixture(selected=False)
    assert wall.refresh_policy == "full"
    assert tuple(wall.state_dict()) == NativeShellWall._state_names
    assert "refresh_execution" not in wall.reference_identity


def test_reuse_retains_full_paths_reanchors_legacy_force_and_reduces_margin():
    wall, x = fixture()
    reference, _ = fixture(selected=False)
    wall.update_candidates(x)
    reference.update_candidates(x)
    original_margin = wall.search_margin.clone()
    old = x.clone()
    x = x + torch.tensor([[[1e-6, 0, 1e-6], [0, 0, 0]]])
    wall.advance(old, x, 2e-6)
    reference.advance(old, x, 2e-6)
    path = wall.search_query_path.clone()
    wall.update_candidates(x)
    reference.update_candidates(x)
    assert wall.refresh_report() == dict(
        policy="static_certified",
        full_queries=1,
        reused_queries=1,
        ledger_full_queries=1,
        tie_full_queries=0,
        inactive_only_reuse=False,
    )
    assert wall.search_query_path[0, 0] > 0 and wall.path_bound.max() == 0
    torch.testing.assert_close(
        wall.margin[0, 0], original_margin[0, 0] - 2 * path[0, 0], rtol=0, atol=1e-18
    )
    torch.testing.assert_close(
        wall.start_distance, reference.start_distance, rtol=2e-14, atol=2e-18
    )
    for a, b in zip(force(wall, x), force(reference, x), strict=True):
        torch.testing.assert_close(a, b, rtol=2e-12, atol=2e-12)
    assert bool(wall.candidate_coverage())
    assert torch.isinf(wall.margin[0, 1]) and torch.isfinite(wall.search_margin[0, 1])


def test_epoch_mask_and_untracked_query_jump_force_original_discovery():
    wall, x = fixture()
    wall.update_candidates(x)
    wall.update_candidates(x)
    assert wall.refresh_report()["reused_queries"] == 1
    epoch = wall.search_epoch.clone()
    wall.active_nodes.fill_(True)
    assert not bool(wall.candidate_coverage())
    wall.update_candidates(x)
    assert wall.search_epoch > epoch and wall.refresh_report()["full_queries"] == 2
    jumped = x.clone()
    jumped[0, 0, 0] += 1e-6
    wall.update_candidates(jumped)
    assert not bool(wall.refresh_reused[0, 0])
    wall.invalidate_refresh_epoch()
    assert not bool(wall.candidate_coverage())
    wall.update_candidates(jumped)
    assert wall.refresh_report()["full_queries"] == 2


def test_all_new_history_is_atomic_and_invalid_bounds_fail_closed():
    wall, x = fixture()
    wall.update_candidates(x)
    wall.update_candidates(x)
    saved = wall.state_dict()
    wall.accumulate_world_path(torch.full_like(wall.path_bound, 1e-6))
    wall.load_state_dict(saved)
    assert state_equal(saved, wall.state_dict())
    bad = copy.deepcopy(saved)
    bad["search_margin"].fill_(float("inf"))
    with pytest.raises(ValueError, match="Unmasked"):
        wall.load_state_dict(bad)
    assert state_equal(saved, wall.state_dict())
    bad = copy.deepcopy(saved)
    bad["search_epoch"] = torch.tensor(0.5)
    with pytest.raises(ValueError, match="integer"):
        wall.load_state_dict(bad)
    wall.accumulate_world_path(torch.full_like(wall.path_bound, -1e-6))
    assert not bool(wall.candidate_coverage())
    with pytest.raises(NativeWallCoverageError, match="path"):
        wall.update_candidates(x)
    wall.load_state_dict(saved)
    assert state_equal(saved, wall.state_dict())


def test_no_hidden_refresh_or_retry_when_a_reused_end_certificate_expires():
    wall, x = fixture()
    wall.update_candidates(x)
    wall.update_candidates(x)
    saved = wall.state_dict()
    statistics = wall.refresh_statistics.clone()
    increment = torch.zeros_like(wall.path_bound)
    increment[0, 0] = wall.margin[0, 0] * 0.6
    wall.accumulate_world_path(increment)
    assert not bool(wall.candidate_coverage())
    assert torch.equal(statistics, wall.refresh_statistics)
    assert wall.path_bound[0, 0] > 0
    wall.load_state_dict(saved)
    assert state_equal(saved, wall.state_dict())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_selected_global_rows_and_retained_distances_match_full_and_force(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    wall, x = fixture(device, dtype=torch.float32)
    reference, _ = fixture(device, selected=False, dtype=torch.float32)
    wall.update_candidates(x)
    reference.update_candidates(x)
    if device == "cuda":
        full = wall._execution.candidate_distances(x)
        ids = torch.tensor([1], device=device)
        selected = wall._execution.candidate_distances(x, query_ids=ids)
        torch.testing.assert_close(
            selected, full.reshape(-1, full.shape[-1])[ids][None], rtol=0, atol=0
        )
        retained = wall._execution.retained_candidate_distances(x, wall.candidates)
        torch.testing.assert_close(retained, full.gather(-1, wall.candidates), rtol=0, atol=0)
    old = x.clone()
    x = x + torch.tensor([[[1e-6, 0, 1e-6], [0, 0, 0]]], device=device)
    wall.advance(old, x, 2e-6)
    reference.advance(old, x, 2e-6)
    wall.update_candidates(x)
    reference.update_candidates(x)
    torch.testing.assert_close(wall.candidates, reference.candidates, rtol=0, atol=0)
    for a, b in zip(force(wall, x), force(reference, x), strict=True):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_folded_zero_distance_tie_retains_original_full_slot_vjp(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    vertices = np.array(
        [
            [0.0, 0, 0],
            [0.01, 0, 0],
            [0, 0.01, 0],
            [0, 0, 0.01],
            [0, 0, -0.01],
            [0.01, 0, -0.01],
            [0, 0.01, -0.01],
            [0, 0, -0.02],
            [0.01, 0, -0.02],
            [0, 0.01, -0.02],
        ]
    )
    triangles = np.array([[0, 1, 2], [1, 0, 3], [4, 5, 6], [7, 8, 9]])
    kwargs = dict(
        device=device, dtype=torch.float32, node_count=3, candidates=3, closed_boundary=False
    )
    wall = NativeShellWall(
        vertices, triangles, np.ones(4, bool), **kwargs, refresh_policy="static_certified"
    )
    reference = NativeShellWall(vertices, triangles, np.ones(4, bool), **kwargs)
    reference.set_execution_backend("static_closest_cached")
    for w in (wall, reference):
        w.active_nodes.copy_(torch.tensor([True, False, True], device=device))
        w.half_thickness.fill_(0.0002)
    x = torch.tensor(
        [[[0.0, 0, 0], [0.003, 0.001, 0.001], [0.001, 0.001, 0.002]]],
        device=device,
        dtype=torch.float64,
    )
    for _ in range(2):
        wall.update_candidates(x)
        reference.update_candidates(x)
        torch.testing.assert_close(wall.candidates, reference.candidates, rtol=0, atol=0)
        for a, b in zip(force(wall, x), force(reference, x), strict=True):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
    assert wall.refresh_report()["full_queries"] == 2  # Tied dynamic + FULL ledger.


def test_far_exact_ties_force_full_before_block_without_changing_tie_rule():
    wall, x = fixture(tied=True)
    reference, _ = fixture(tied=True, selected=False)
    for _ in range(2):
        wall.update_candidates(x)
        reference.update_candidates(x)
    assert wall.refresh_report()["tie_full_queries"] == 1
    assert wall.refresh_report()["full_queries"] == 2
    assert not bool(wall.refresh_reused.any())
    torch.testing.assert_close(wall.candidates, reference.candidates, rtol=0, atol=0)
