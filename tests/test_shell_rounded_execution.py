"""Reference-order checks for the experimental rounded hybrid executor."""

import gc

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
from cardioforger.components.shell_commissural_fusion import CommissuralFusion
from cardioforger.components.shell_rounded_execution import RoundedGraphRunner
from cardioforger.components.shell_wall_contact import NativeShellWall


@pytest.fixture(autouse=True)
def collect_previous_runners():
    """Collect discarded runners before each test: every runner compiles its own CuPy
    module, and one unloaded by the garbage collector during another runner's graph
    capture (global mode) invalidates that capture (as in test_shell_rounded_device)."""
    gc.collect()
    yield


def fixture(*, fusion=False):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for the experimental hybrid executor")
    pytest.importorskip("cupy")
    mesh = disc_mesh(0.003, rings=2, sectors=8, z=0.0001)
    if fusion:
        n = len(mesh.vertices)
        mesh = ShellMesh(
            np.concatenate([mesh.vertices, mesh.vertices]),
            np.concatenate([mesh.triangles, mesh.triangles + n]),
            np.zeros(2 * len(mesh.triangles), dtype=np.int64),
            np.concatenate([mesh.fixed, mesh.fixed]),
        )
    shell = LeafletShell(
        mesh,
        ShellMaterial(),
        BenchOptions(
            dt_s=2e-6,
            wall_radius_m=None,
            bending_law="hinge",
            edge_viscosity_per_s=30.0,
            contact_normal_damping_per_s=100.0,
        ),
        device="cuda:0",
        dtype=torch.float32,
    )
    wall = NativeShellWall(
        [[-0.01, -0.01, 0], [0.01, -0.01, 0], [0.01, 0.01, 0], [-0.01, 0.01, 0]],
        [[0, 1, 2], [0, 2, 3]],
        [True, True],
        device="cuda:0",
        dtype=torch.float32,
        node_count=len(mesh.vertices),
        candidates=2,
        closed_boundary=False,
    )
    shell.set_native_wall(wall)
    if fusion:
        operator = CommissuralFusion([[1, n + 1]], shell.mass64, {"test": "disjoint free pair"})
        shell.set_commissural_fusion(operator)
    return shell


@pytest.mark.parametrize("steps", [1, 3])
@pytest.mark.parametrize("fusion", [False, True])
def test_hybrid_reference_order_preserves_supports_wall_path_and_equality(steps, fusion):
    reference, candidate = fixture(fusion=fusion), fixture(fusion=fusion)
    rrun, rx, rv, rp = reference.graph_runner(steps)
    obj = RoundedGraphRunner(candidate, steps)
    run, x, v, pressure = obj.runner()
    rp.fill_(7.0)
    pressure.copy_(rp)
    # Initial radial perturbation excites bending/membrane as well as wall contact.
    rx[:, :9, 2].add_(torch.linspace(0, 2e-6, 9, device=rx.device))
    if fusion:
        rx.copy_(reference.commissural_fusion.project_positions(rx))
    x.copy_(rx)
    rrun()
    run()
    assert torch.isfinite(x).all() and torch.isfinite(v).all()
    assert torch.equal(x[:, candidate.fixed], candidate.X_start64[None, candidate.fixed])
    torch.testing.assert_close(x, rx, rtol=0, atol=2e-9)
    torch.testing.assert_close(v, rv, rtol=2e-3, atol=2e-5)
    torch.testing.assert_close(
        candidate.native_wall.path_bound, reference.native_wall.path_bound, rtol=2e-3, atol=2e-9
    )
    assert candidate.native_wall.candidate_coverage()
    if fusion:
        pairs = candidate.commissural_fusion.pairs
        assert torch.equal(x[:, pairs[:, 0]], x[:, pairs[:, 1]])
        assert torch.equal(v[:, pairs[:, 0]], v[:, pairs[:, 1]])


def test_hybrid_rejects_motion_without_stepping():
    shell = fixture()
    obj = RoundedGraphRunner(shell, 1)
    before = obj.x.clone()
    shell.native_wall.velocities.fill_(1)
    with pytest.raises(ValueError, match="static native"):
        obj.run()
    assert torch.equal(obj.x, before)


def test_hybrid_requires_cuda_force_dtype():
    shell = LeafletShell(
        disc_mesh(0.003, rings=1, sectors=8),
        ShellMaterial(),
        BenchOptions(),
        device="cpu",
        dtype=torch.float64,
    )
    with pytest.raises(ValueError, match="CUDA FP32"):
        RoundedGraphRunner(shell, 1)


def triangle_case(material, *, paired=False):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for hybrid force boundary checks")
    pytest.importorskip("cupy")
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    triangles, labels = np.array([[0, 1, 2]]), np.array([0])
    if paired:
        vertices = np.concatenate([vertices, vertices + np.array([0, 0, 0.0002])])
        triangles, labels = np.array([[0, 1, 2], [3, 5, 4]]), np.array([0, 1])
    mesh = ShellMesh(vertices, triangles, labels, np.zeros(len(vertices), dtype=bool))
    shell = LeafletShell(
        mesh,
        material,
        BenchOptions(
            dt_s=2e-6,
            wall_radius_m=None,
            bending_law="hinge",
            edge_viscosity_per_s=0,
            contact_normal_damping_per_s=100.0,
        ),
        device="cuda:0",
        dtype=torch.float32,
    )
    wall = NativeShellWall(
        [[-4, -4, -1], [4, -4, -1], [4, 4, -1], [-4, 4, -1]],
        [[0, 1, 2], [0, 2, 3]],
        [True, True],
        device="cuda:0",
        dtype=torch.float32,
        node_count=len(mesh.vertices),
        candidates=2,
        closed_boundary=False,
    )
    shell.set_native_wall(wall)
    return shell


def gpu_core_forces(obj):
    import cupy

    obj._refresh()
    with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        return obj.core_forces().clone()


def test_hybrid_membrane_qcap_tie_retains_torch_minimum_half_gradient():
    shell = triangle_case(ShellMaterial(c0_pa=0.0, c1_pa=100.0, c2=0.01))
    shell.q_cap = 5.0625
    obj = RoundedGraphRunner(shell, 1)
    obj.x.mul_(2)
    # F=2I => C=4I => q=8+1/16-3, exactly represented in FP32.
    expected = shell.forces(obj.x, obj.pressure)
    actual = gpu_core_forces(obj)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)


def test_hybrid_membrane_det_floor_retains_torch_clamp_inclusive_gradient():
    shell = triangle_case(ShellMaterial(c0_pa=1.0, c1_pa=0.0, c2=0.0))
    shell.q_cap = 1.0
    obj = RoundedGraphRunner(shell, 1)
    obj.x[:, 2, 1] = 1e-6
    # F=diag(1,1e-6); its FP32 determinant lands exactly on the clamp value.
    y = obj.x.to(torch.float32)
    ds = torch.stack([y[:, 1] - y[:, 0], y[:, 2] - y[:, 0]], dim=-1)
    f = ds @ shell.dm_inv
    c = f.transpose(-1, -2) @ f
    raw = c[..., 0, 0] * c[..., 1, 1] - c[..., 0, 1] * c[..., 1, 0]
    assert float(raw) == float(np.float32(1e-12))
    expected = shell.forces(obj.x, obj.pressure)
    actual = gpu_core_forces(obj)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)


def test_hybrid_core_retains_active_opposing_leaflet_contact_force():
    shell = triangle_case(ShellMaterial(), paired=True)
    obj = RoundedGraphRunner(shell, 1)
    obj._refresh()
    active = shell._contact_pairs(obj.x.to(shell.dtype))[0]
    assert active.any()
    expected = shell.forces(obj.x, obj.pressure)
    actual = gpu_core_forces(obj)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)
