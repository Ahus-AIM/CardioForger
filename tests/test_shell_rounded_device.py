"""Device-resident rounded shell execution against the hybrid_fast reference executor."""

import gc
from dataclasses import replace

import numpy as np
import pytest
import torch

from cardioforger.components.leaflet_shell import (
    BenchOptions,
    LeafletShell,
    ShellMaterial,
    ShellMesh,
    disc_mesh,
)
from cardioforger.components.shell_wall_contact import (
    NativeShellWall,
    NativeWallCoverageError,
)


@pytest.fixture(autouse=True)
def collect_previous_runners():
    """Collect discarded runners before each test: a CuPy module unloaded by the garbage
    collector during a graph capture (global mode) invalidates that capture. Production
    runners live for the process; the hybrid_fast reference compiles one module per runner."""
    gc.collect()
    yield


def paired_fixture(*, execution="hybrid_fast", gap_m=0.0003, friction=5e4, wall_candidates=2):
    """Two overlapping disc leaflets (opposing-leaflet contact) above a cached static root."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for the rounded shell executors")
    pytest.importorskip("cupy")
    disc = disc_mesh(0.003, rings=3, sectors=10, z=0.0002)
    n = len(disc.vertices)
    upper = disc.vertices + np.array([0.0002, 0.0, gap_m])
    mesh = ShellMesh(
        np.concatenate([disc.vertices, upper]),
        np.concatenate([disc.triangles, disc.triangles[:, ::-1] + n]),
        np.concatenate([np.zeros(len(disc.triangles)), np.ones(len(disc.triangles))]).astype(
            np.int64
        ),
        np.concatenate([disc.fixed, disc.fixed]),
    )
    options = BenchOptions(
        dt_s=2e-6,
        wall_radius_m=None,
        bending_law="hinge",
        edge_viscosity_per_s=2e4,
        contact_friction_per_s=friction,
        contact_normal_damping_per_s=5e4,
        self_contact=True,
        self_contact_rings=0,
        contact_candidates=6,
        self_contact_candidates=8,
    )
    shell = LeafletShell(mesh, ShellMaterial(), options, device="cuda:0", dtype=torch.float32)
    wall = NativeShellWall(
        [[-0.01, -0.01, 0], [0.01, -0.01, 0], [0.01, 0.01, 0], [-0.01, 0.01, 0], [0, 0, 0.002]],
        [[0, 1, 2], [0, 2, 3], [0, 1, 4]],
        [True, True, True],
        device="cuda:0",
        dtype=torch.float32,
        node_count=len(mesh.vertices),
        candidates=wall_candidates,
        closed_boundary=False,
    )
    wall.half_thickness.copy_(0.5 * shell.vertex_thickness)
    wall.set_execution_backend("static_closest_cached")
    shell.set_native_wall(wall)
    shell.rounded_force_execution = execution
    return shell


def runner(execution, steps, **kwargs):
    shell = paired_fixture(execution=execution, **kwargs)
    return shell, shell.graph_runner(steps)


def advance(run_tuple, blocks, pressure_pa):
    run, x, v, pressure = run_tuple
    owner = run.__self__
    if getattr(owner, "interval", False):
        owner.step_interval([pressure_pa] * blocks)
    else:
        for _ in range(blocks):
            pressure.fill_(pressure_pa)
            run()
    return x, v


def assert_within_repeat_floor(execution, steps, blocks, pressure_pa):
    """Candidate vs reference within 4x the reference's own run-to-run spread (FP32 atomics:
    measured on the RTX 5090 up to 3e-12 m in x and 1.6e-7 m/s in v, |v| <= 2.3 m/s)."""
    _, reference = runner("hybrid_fast", steps)
    rx, rv = (t.clone() for t in advance(reference, blocks, pressure_pa))
    _, repeat = runner("hybrid_fast", steps)
    fx, fv = advance(repeat, blocks, pressure_pa)
    floor_x = max(float((fx - rx).abs().max()), 2e-12)
    floor_v = max(float((fv - rv).abs().max()), 1e-7)
    shell, candidate = runner(execution, steps)
    x, v = advance(candidate, blocks, pressure_pa)
    assert torch.isfinite(x).all() and torch.isfinite(v).all()
    assert torch.equal(x[:, shell.fixed], shell.X_start64[None, shell.fixed])
    torch.testing.assert_close(x, rx, rtol=0, atol=4 * floor_x)
    torch.testing.assert_close(v, rv, rtol=0, atol=4 * floor_v)
    return shell, reference


def test_fused_substep_contacts_are_active_in_the_fixture():
    shell, (run, x, _v, _pressure) = runner("hybrid_device", 2)
    run.__self__._refresh()
    active = shell._contact_pairs(x.to(shell.dtype))[0]
    assert active.any()
    assert run.__self__.fused and run.__self__.interval


@pytest.mark.parametrize("execution", ["hybrid_fused", "hybrid_interval", "hybrid_device"])
@pytest.mark.parametrize("blocks", [1, 3])
def test_device_executions_follow_the_reference_within_its_repeat_floor(execution, blocks):
    shell, reference = assert_within_repeat_floor(execution, 4, blocks, -900.0)
    torch.testing.assert_close(
        shell.native_wall.path_bound,
        reference[0].__self__.shell.native_wall.path_bound,
        rtol=1e-6,
        atol=1e-12,
    )


def test_interval_execution_repeats_the_per_block_executor():
    # Same kernels in the same order as hybrid_fast, one graph per step.
    assert_within_repeat_floor("hybrid_interval", 3, 4, 1200.0)


def test_interval_graph_is_captured_once_and_reused():
    _, candidate = runner("hybrid_device", 2)
    owner = candidate[0].__self__
    assert not owner.interval_captured(3)
    advance(candidate, 3, 100.0)
    graph = owner.interval_graphs[3]
    advance(candidate, 3, 100.0)
    assert owner.interval_graphs[3] is graph and owner.interval_captured(3)


def test_prepared_interval_is_state_neutral_and_replayed():
    shell, candidate = runner("hybrid_device_bp", 2)
    owner = candidate[0].__self__
    before = [t.clone() for t in (owner.x, owner.v)]
    wall = {k: v.clone() for k, v in shell.native_wall.state_dict().items() if torch.is_tensor(v)}
    assert owner.prepare_interval(3) and not owner.prepare_interval(3)
    graph = owner.interval_graphs[3]
    assert torch.equal(owner.x, before[0]) and torch.equal(owner.v, before[1])
    for k, v in shell.native_wall.state_dict().items():
        if k in wall:
            assert torch.equal(v, wall[k]), k
    x, v = (t.clone() for t in advance(candidate, 3, 100.0))
    assert owner.interval_graphs[3] is graph
    _, lazy = runner("hybrid_device_bp", 2)
    _, repeat = runner("hybrid_device_bp", 2)
    lx, lv = (t.clone() for t in advance(lazy, 3, 100.0))
    rx, rv = advance(repeat, 3, 100.0)
    floor_x = max(float((rx - lx).abs().max()), 2e-12)
    floor_v = max(float((rv - lv).abs().max()), 1e-7)
    torch.testing.assert_close(x, lx, rtol=0, atol=4 * floor_x)
    torch.testing.assert_close(v, lv, rtol=0, atol=4 * floor_v)


def test_interval_coverage_failure_raises_for_the_step():
    shell, candidate = runner("hybrid_device", 2)
    owner = candidate[0].__self__
    advance(candidate, 2, 0.0)
    # An impossible certificate margin must fail the accumulated per-step check.
    original = shell.native_wall.candidate_coverage

    def failing():
        return original() & torch.zeros((), dtype=torch.bool, device=shell.device)

    shell.native_wall.candidate_coverage = failing
    owner.interval_graphs.clear()
    with pytest.raises(NativeWallCoverageError):
        owner.step_interval([0.0, 0.0])


def test_interval_inside_its_certificate_takes_the_unchanged_graph_path():
    _, candidate = runner("hybrid_device_bp", 2)
    advance(candidate, 3, 100.0)
    advance(candidate, 3, 100.0)
    report = candidate[0].__self__.certificate_report()
    assert report["intervals"] == 2 and report["intervals_redone_with_rebuild"] == 0
    assert report["queries_rebuilt"] == 0 and 0 <= report["worst_two_path_over_margin"] < 1


@pytest.mark.parametrize("execution", ["hybrid_device", "hybrid_device_bp"])
def test_interval_past_its_certificate_is_redone_with_the_rebuild_and_equals_the_dense_wall(
    execution,
):
    """A margin spent within a block (forced here by scaling every refreshed margin down) makes
    the step redo its interval from the saved start with the neighbour-list rebuild; the result
    equals the run whose wall candidates are all faces (the dense search)."""
    shell, candidate = runner(execution, 4)
    wall = shell.native_wall
    refresh = wall.update_candidates

    def thin_margin(x):
        refresh(x)
        wall.margin.mul_(1e-6)

    wall.update_candidates = thin_margin
    owner = candidate[0].__self__
    x, v = (t.clone() for t in advance(candidate, 3, 2.0e4))
    report = owner.certificate_report()
    assert report["worst_two_path_over_margin"] > 1  # the graph's block did run past it
    assert report["intervals_redone_with_rebuild"] == 1 and report["queries_rebuilt"] > 0
    _, dense = runner(execution, 4, wall_candidates=3)
    assert dense[0].__self__.shell.native_wall.all_faces
    dx, dv = advance(dense, 3, 2.0e4)
    torch.testing.assert_close(x, dx, rtol=0, atol=1e-9)
    torch.testing.assert_close(v, dv, rtol=0, atol=1e-5)
    # The next interval, with the certificate refreshed, goes back to the graph.
    advance(candidate, 3, 2.0e4)
    assert owner.certificate_report()["intervals"] == 2


def test_interval_guard_detects_changed_root():
    shell, candidate = runner("hybrid_device", 2)
    advance(candidate, 1, 0.0)
    shell.native_wall.positions[0, 0] += 1e-4
    with pytest.raises(ValueError, match="Cached wall geometry"):
        candidate[0].__self__.step_interval([0.0])


def test_device_broad_phase_selects_equally_near_candidate_sets():
    shell, (run, x, _v, _pressure) = runner("hybrid_device_bp", 2)
    owner = run.__self__
    owner._refresh()  # Torch reference broad phase
    torch_sets = (owner.cand1.clone(), owner.cand2.clone())
    owner._broad_phase()
    a, b, c = shell._corners(x)
    centroid = ((a + b + c) / 3)[0]
    for expected, actual in zip(torch_sets, (owner.cand1, owner.cand2), strict=True):
        assert (expected >= 0).any()

        def distances(ids):
            d = (centroid[ids.clamp_min(0).long()] - x[0][:, None]).norm(dim=-1)
            return torch.where(ids >= 0, d, torch.inf).sort(-1).values

        torch.testing.assert_close(
            distances(actual[0]), distances(expected[0]), rtol=1e-5, atol=1e-9
        )


def test_fused_requires_the_supported_configuration():
    shell = paired_fixture()
    from cardioforger.components.shell_rounded_device import RoundedDeviceGraphRunner

    shell.options = replace(shell.options, edge_viscosity_per_s=0.0)
    assert not RoundedDeviceGraphRunner(shell, 1, interval=False).fused


# ------------------------------------------------- deterministic (fixed-order) sums
@pytest.mark.parametrize("execution", ["hybrid_fused", "hybrid_device", "hybrid_device_bp"])
def test_deterministic_sums_follow_the_reference_within_its_repeat_floor(execution):
    shell, _ = assert_within_repeat_floor(execution, 4, 3, -900.0)
    assert shell.executor_buffers.deterministic


@pytest.mark.parametrize("execution", ["hybrid_fused", "hybrid_device", "hybrid_device_bp"])
def test_deterministic_sums_are_bitwise_reproducible(execution):
    # Fresh shells and runners: setup sums and every replayed substep are atomic-free.
    results = []
    for _ in range(2):
        shell, candidate = runner(execution, 4)
        owner = candidate[0].__self__
        assert owner.deterministic
        # Active leaflet contact, both candidate sets, and contributing corner lists.
        assert owner.k1 and owner.k2
        results.append([t.clone() for t in advance(candidate, 3, -900.0)])
        assert int(owner._pair_flags.sum()) > 0 and int(owner._corner_start[-1]) > 0
        results[-1].append(shell.native_wall.path_bound.clone())
    for first, second in zip(*results, strict=True):
        assert torch.equal(first, second)


def test_deterministic_sums_leave_the_unfused_executor_unchanged():
    _, candidate = runner("hybrid_interval", 2)
    assert not candidate[0].__self__.deterministic


def test_deterministic_corner_lists_are_sorted_and_complete():
    shell, (run, _x, _v, _pressure) = runner("hybrid_device_bp", 2)
    owner = run.__self__
    owner._refresh()
    torch.cuda.synchronize()
    split, nodes = owner._pair_split, len(shell.X)
    cand = torch.cat((owner.cand1[0, :, : owner.k1].reshape(-1), owner.cand2[0].reshape(-1)))
    pairs = torch.nonzero(cand >= 0).flatten()
    keys = (3 * pairs[:, None] + torch.arange(3, device=pairs.device)).reshape(-1)
    owners = owner.tri[cand[pairs].long()].reshape(-1).long()
    start = owner._corner_start.long()
    assert int(start[-1]) == len(keys)
    for vertex in range(nodes):
        expected = keys[owners == vertex].sort().values
        listed = owner._corner_key[start[vertex] : start[vertex + 1]].long()
        assert torch.equal(listed, expected)
        assert int(owner._corner_count1[vertex]) == int((expected < 3 * split).sum())


def test_setup_index_add_is_the_host_order_sum():
    from cardioforger.components.shell_wall_contact import setup_index_add_

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    generator = torch.Generator().manual_seed(3)
    index = torch.randint(0, 17, (4000,), generator=generator)
    values = torch.rand(4000, 3, generator=generator, dtype=torch.float64)
    target = torch.zeros(17, 3, dtype=torch.float64, device="cuda:0")
    result = setup_index_add_(target, 0, index.cuda(), values.cuda())
    assert result is target
    expected = torch.zeros(17, 3, dtype=torch.float64).index_add_(0, index, values)
    assert torch.equal(result.cpu(), expected)
