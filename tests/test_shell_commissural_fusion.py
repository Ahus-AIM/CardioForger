"""Anatomical selection and ideal nodal fusion invariants; no chronic-AS claim."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from cardioforger.components.leaflet_shell import (
    BenchOptions,
    LeafletShell,
    ShellMaterial,
    ShellMesh,
)
from cardioforger.components.shell_commissural_fusion import (
    LAW,
    SCHEMA,
    CommissuralFusion,
    prepare_fusion,
    reference_identity,
    select_fusion_patches,
)


def test_mass_projection_preserves_center_momentum_and_unselected_nodes():
    mass = torch.tensor([1.0, 3.0, 2.0, 4.0, 5.0], dtype=torch.float64)
    op = CommissuralFusion([[0, 1], [2, 3]], mass, {"law": LAW})
    x = torch.tensor(
        [[[1.0, 2, 3], [3.0, 0, 2], [-1.0, 0, 4], [2.0, 2, -1], [9.0, 9, 9]]], dtype=torch.float64
    )
    v = torch.tensor(
        [[[0.1, 2, 3], [3, 0.2, 2], [-1.0, 0, 0.4], [2.0, 2, -1], [9.0, 9, 9]]], dtype=torch.float64
    )
    xx, vv = op.project_state(x, v)
    assert torch.equal(xx[:, 0], xx[:, 1]) and torch.equal(xx[:, 2], xx[:, 3])
    assert torch.equal(vv[:, 0], vv[:, 1]) and torch.equal(vv[:, 2], vv[:, 3])
    torch.testing.assert_close(
        (mass[None, :, None] * xx).sum(1), (mass[None, :, None] * x).sum(1), rtol=0, atol=1e-14
    )
    torch.testing.assert_close(
        (mass[None, :, None] * vv).sum(1), (mass[None, :, None] * v).sum(1), rtol=0, atol=1e-14
    )
    assert float(op.last_kinetic_work[0]) < 0
    torch.testing.assert_close(
        op.last_impulse.sum(1), torch.zeros((1, 3), dtype=torch.float64), rtol=0, atol=1e-14
    )
    assert torch.equal(xx[:, 4], x[:, 4]) and torch.equal(vv[:, 4], v[:, 4])
    assert op.canonical_vertex_ids.tolist() == [0, 0, 2, 2, 4]
    # Projection is a physical intervention, not mutation of the source checkpoint.
    assert not torch.equal(x[:, 0], x[:, 1])


def test_velocity_reaction_has_zero_torque_when_joint_is_coincident():
    mass = torch.tensor([1.0, 3.0], dtype=torch.float64)
    op = CommissuralFusion([[0, 1]], mass, {})
    x = torch.tensor([[[1.0, 2, 3], [1.0, 2, 3]]], dtype=torch.float64)
    v = torch.tensor([[[0.1, 2, 3], [3, 0.2, 2]]], dtype=torch.float64)
    op.project_velocities(v)
    torch.testing.assert_close(
        torch.linalg.cross(x, op.last_impulse).sum(1),
        torch.zeros((1, 3), dtype=torch.float64),
        rtol=0,
        atol=1e-14,
    )


@pytest.mark.parametrize("pairs", [[[0, 1], [1, 2]], [[0, 0]], [[0, 5]]])
def test_overlapping_or_invalid_pairs_rejected(pairs):
    with pytest.raises(ValueError, match="Disjoint"):
        CommissuralFusion(pairs, torch.ones(4, dtype=torch.float64), {})


@pytest.fixture(scope="module")
def geometry():
    from cardioforger.components.rounded_aortic_geometry import (
        generate_rounded_aortic_geometry,
    )
    from cardioforger.components.rounded_aortic_mechanical_geometry import (
        build_rounded_mechanical_geometry,
    )

    return build_rounded_mechanical_geometry(generate_rounded_aortic_geometry())["arrays"]


def test_three_small_commissural_patches_preserve_all_fixed_posts(geometry):
    spec = select_fusion_patches(geometry)
    pairs = np.asarray(spec["pairs"])
    assert pairs.shape == (9, 2) and len(np.unique(pairs)) == 18
    assert not geometry["fixed_mask"][pairs].any()
    assert len(spec["commissures"]) == 3
    for patch in spec["commissures"]:
        a, b = patch["sides"]
        assert a["cusp"] != b["cusp"]
        assert geometry["fixed_mask"][[a["post"], b["post"]]].all()
        np.testing.assert_array_equal(
            geometry["reference_vertices_m"][a["post"]], geometry["reference_vertices_m"][b["post"]]
        )
        assert len(a["nodes"]) == len(b["nodes"]) == 3
        assert geometry["band_mask"][a["nodes"]].all() and geometry["band_mask"][b["nodes"]].all()
    with pytest.raises(ValueError, match="exactly two"):
        select_fusion_patches(geometry, 3)


def simple_shell(device="cpu"):
    x = np.array(
        [
            [0.0, 0, 0],
            [0.002, 0, 0],
            [0, 0.002, 0],
            [0.0002, 0, 0.0001],
            [0.0022, 0, 0.0001],
            [0.0002, 0.002, 0.0001],
        ]
    )
    mesh = ShellMesh(x, np.array([[0, 1, 2], [3, 4, 5]]), np.array([0, 1]), np.zeros(6, dtype=bool))
    shell = LeafletShell(
        mesh,
        ShellMaterial(),
        BenchOptions(contact_distance_m=1e-6),
        device=device,
        dtype=torch.float64,
    )
    spec = {
        "schema": SCHEMA,
        "law": LAW,
        "reference_geometry_sha256": reference_identity(
            mesh.vertices, mesh.triangles, mesh.leaflet_of_triangle, mesh.fixed
        ),
        "pairs": [[0, 3]],
        "outer_edge_segments": 2,
        "commissures": [],
        "contact_policy": "exact-counterpart-face-adjacency",
    }
    return mesh, shell, spec


def test_counterpart_incidence_exclusion_and_state_independent_identity():
    mesh, shell, spec = simple_shell()
    x, v = shell.initial_state()
    original = shell.contact_mask.clone()
    op, info = prepare_fusion(mesh, shell, x, v, spec, audit=False)
    expected = original.clone()
    expected[0, 1] = False
    expected[3, 0] = False
    assert torch.equal(shell.contact_mask, expected)
    assert info["initial_projection_applied"] is False
    mesh2, shell2, spec2 = simple_shell()
    x2, v2 = shell2.initial_state()
    op2, _ = prepare_fusion(mesh2, shell2, x2 + 1, v2 + 2, spec2, audit=False)
    assert op.identity == op2.identity
    wrong = deepcopy(spec)
    wrong["reference_geometry_sha256"] = "different"
    with pytest.raises(ValueError, match="another reference"):
        prepare_fusion(mesh2, shell2, x2, v2, wrong, audit=False)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for actual constraint stepping"
)
def test_cuda_step_keeps_shared_dofs_coincident_without_stiff_penalty():
    from cardioforger.components.fused_shell import fused_supported

    mesh, shell, spec = simple_shell("cuda:0")
    x, v = shell.initial_state()
    op, _ = prepare_fusion(mesh, shell, x, v, spec, audit=False)
    x, v = op.project_state(x, v)
    shell.set_commissural_fusion(op)
    assert "fusion" in fused_supported(shell)
    for _ in range(5):
        x, v = shell.step(x, v, torch.tensor([100.0], dtype=torch.float64, device="cuda:0"))
        assert torch.equal(x[:, 0], x[:, 3]) and torch.equal(v[:, 0], v[:, 3])
        assert torch.isfinite(x).all() and torch.isfinite(v).all()
