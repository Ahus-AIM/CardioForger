"""Nested coarse EP preparation and explicit fine-to-coarse state transfer."""

import numpy as np
import pytest
import torch

from cardioforger.electrical.coarse_prepare import (
    assemble_operators,
    map_stimulation,
    refine_tetrahedra,
    signed_volumes,
)

PARENT = np.array([[0.0, 0.0, 0.0], [2.0, 0.1, 0.0], [0.3, 1.5, 0.2], [0.1, 0.4, 1.8]])


def test_red_refinement_partitions_parent_and_survives_affine_motion():
    nodes, cells, parent, central = refine_tetrahedra(PARENT, np.array([[0, 1, 2, 3]]))
    assert nodes.shape == (10, 3) and cells.shape == (8, 4)
    volumes = signed_volumes(nodes, cells)
    assert (volumes > 0).all()
    np.testing.assert_allclose(volumes.sum(), signed_volumes(PARENT, np.array([[0, 1, 2, 3]]))[0])
    assert (parent == 0).all() and central.sum() == 4
    centroid = PARENT.mean(0)
    for cell in cells[central]:
        # The parent centroid is the midpoint of the shared octahedron diagonal.
        midpoints = nodes[cell][:, None] + nodes[cell][None]
        assert np.isclose(midpoints / 2, centroid).all(-1).any()
    # Children are affine images inside the parent: positive under any J>0 map.
    deformation = np.array([[1.4, 0.6, -0.2], [-0.5, 0.7, 0.3], [0.2, -0.4, 0.9]])
    assert np.linalg.det(deformation) > 0
    assert (signed_volumes(nodes @ deformation.T, cells) > 0).all()


def test_operators_reproduce_exact_linear_field_energy_and_mass():
    nodes, cells, _, _ = refine_tetrahedra(PARENT, np.array([[0, 1, 2, 3]]))
    rng = np.random.default_rng(3)
    basis = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    basis = np.repeat(basis[None] * [1.0, 2.0, 0.5], len(cells), axis=0)
    conductivity = np.zeros((256, 3))
    conductivity[7] = [0.3, 0.1, 0.05]
    mass, stiffness = assemble_operators(nodes, cells, basis, np.full(len(cells), 7), conductivity)
    volume = signed_volumes(PARENT * 0.001, np.array([[0, 1, 2, 3]]))[0]
    np.testing.assert_allclose(mass.sum(), volume)
    np.testing.assert_allclose(stiffness @ np.ones(len(nodes)), 0, atol=1e-18)
    q = basis[0] / np.linalg.norm(basis[0], axis=0)
    tensor = q @ np.diag(conductivity[7]) @ q.T
    gradient = np.array([1.0, -2.0, 0.5])
    field = (nodes * 0.001) @ gradient
    np.testing.assert_allclose(field @ stiffness @ field, volume * gradient @ tensor @ gradient)
    np.testing.assert_array_equal(stiffness.indptr, mass.indptr)


def test_stimulus_mapping_keeps_every_cluster_and_rejects_conflicts():
    fine_points = np.array([[0.0, 0, 0], [5.0, 0, 0], [10.0, 0, 0]])
    labels = np.array([1, 1, 32])
    stimulation = np.array([[0, -80, 0.8, 0.003, 0.16], [2, 80, 0.8, 0.003, 0.0]])
    coarse_points = np.array([[0.4, 0, 0], [6.0, 0, 0], [9.0, 0, 0]])
    family = np.array(["ventricle", "ventricle", "atrium"])
    result = map_stimulation(
        stimulation, fine_points, np.array([1, 1, 2]), coarse_points, family, labels
    )
    np.testing.assert_array_equal(result[:, 0], [0, 2])
    np.testing.assert_array_equal(result[:, 1:], stimulation[:, 1:])
    conflicting = np.array([[0, -80, 0.8, 0.003, 0.16], [1, -80, 0.8, 0.003, 0.17]])
    with pytest.raises(ValueError, match="conflicting"):
        map_stimulation(
            conflicting, fine_points, np.array([1, 0, 2]), coarse_points, family, labels
        )


def test_prepared_operators_equal_cuda_feedback_assembly_at_identity(tmp_path):
    import json

    from scipy import sparse

    from cardioforger.coupling.feedback import DeformationFeedback
    from cardioforger.electrical.electrophysiology import Electrophysiology

    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    nodes, cells, _, _ = refine_tetrahedra(PARENT, np.array([[0, 1, 2, 3]]))
    rng = np.random.default_rng(5)
    basis = rng.normal(size=(len(cells), 3, 3))
    materials = np.array([1, 2, 1, 2, 1, 2, 1, 2])
    conductivity = np.zeros((256, 3))
    conductivity[1], conductivity[2] = [0.84, 0.546, 0.294], [0.28, 0.182, 0.098]
    mass, stiffness = assemble_operators(nodes, cells, basis, materials, conductivity)
    sparse.save_npz(tmp_path / "mass.npz", mass)
    sparse.save_npz(tmp_path / "stiffness.npz", stiffness)
    np.save(tmp_path / "material.npy", np.zeros(len(nodes), dtype=np.int32))
    np.save(tmp_path / "points.npy", nodes)
    np.save(tmp_path / "stimulation.npy", np.empty((0, 5)))
    manifest = {"dt_seconds": 1e-5, "theta": 0.5, "surface_to_volume": 140000}
    manifest["membrane_capacitance"] = 0.01
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    np.save(tmp_path / "cells.npy", cells.astype(np.int32))
    np.save(tmp_path / "basis.npy", basis)
    np.save(tmp_path / "materials.npy", materials.astype(np.int32))
    np.save(tmp_path / "conductivity.npy", conductivity)
    (tmp_path / "feedback.json").write_text("{}")
    ep = Electrophysiology.from_prepared(tmp_path)
    reference = torch.as_tensor(nodes * 0.001, device="cuda:0")
    feedback = DeformationFeedback(ep, tmp_path, reference)
    feedback.update(reference)
    np.testing.assert_allclose(
        feedback.stiffness.cpu().numpy(),
        stiffness.data,
        rtol=1e-11,
        atol=1e-12 * abs(stiffness.data).max(),
    )
    np.testing.assert_allclose(feedback.mass.cpu().numpy(), mass.data, rtol=1e-12)
    assert not feedback.invalid_elements.any()
