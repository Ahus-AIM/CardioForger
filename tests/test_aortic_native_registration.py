"""Explicit native hinge placement preserves older MVC body registration."""

import json

import numpy as np
import pytest

from cardioforger.valves.right_valve_binding import (
    AffineFade,
    PulmonaryRegistration,
)


def registration_fixture():
    root = np.array(
        [
            [x, y, z]
            for z in (0.0, 0.02)
            for x, y in ((-0.01, -0.01), (0.01, -0.01), (0.01, 0.01), (-0.01, 0.01))
        ]
    )
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        faces.extend([[i, j, j + 4], [i, j + 4, i + 4]])
    support = np.array([[0, 3, 7], [0, 3, 7]])
    bary = np.array([[0.6, 0.0, 0.4], [0.4, 0.2, 0.4]])
    hinge = np.einsum("vk,vkc->vc", bary, root[support])
    cusp = np.vstack((hinge, [[0.0, 0.0, 0.012]]))
    binding = AffineFade(
        affine_node_ids=np.arange(8),
        affine_pinv=np.linalg.pinv(np.c_[root, np.ones(8)]),
        fixed_reference_m=root[:4],
        fixed_cell_nodes=np.zeros((4, 4), dtype=np.int64),
        fixed_weights=np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)),
        fade_ids=np.zeros((8, 1), dtype=np.int64),
        fade_weights=np.zeros((8, 1)),
    )
    arrays = {
        "frame_centre_m": np.zeros(3),
        "frame_basis": np.eye(3),
        "root_vertices_m": root.copy(),
        "root_triangles": np.array(faces),
        "root_inlet_vertex_ids": np.arange(4),
        "root_outlet_vertex_ids": np.arange(4, 8),
        "reference_vertices_m": cusp.copy(),
        "fixed_mask": np.array([True, True, False]),
        "wall_lumen_nodes": np.repeat(np.arange(8)[:, None], 3, axis=1),
        "wall_barycentric": np.tile([1.0, 0.0, 0.0], (8, 1)),
        **binding.arrays("binding_"),
    }
    native = {key: value.copy() for key, value in arrays.items()}
    native.update(
        native_hinge_vertex_ids=np.arange(2),
        native_hinge_source_nodes=support,
        native_hinge_barycentric=bary,
        native_hinge_policy=np.asarray("aortic-connected-native-face-hinge-v3"),
        aortic_connected_lumen_provenance_json=np.asarray(
            json.dumps(
                {
                    "policy": "aortic-connected-native-face-hinge-v3",
                    "case_identity": "fixture",
                    "source_node_count": 8,
                    "source_pose": {"kind": "case_reference", "field": "initial_position"},
                    "runtime_scope": "case-reference-held-component-only",
                    "frame_centre_m": [0.0, 0.0, 0.0],
                    "frame_basis": np.eye(3).tolist(),
                }
            )
        ),
    )
    return arrays, native, root


def test_only_declared_hinges_follow_P1_and_legacy_MVC_body_arithmetic_is_unchanged():
    legacy, native, root = registration_fixture()
    old, new = (
        PulmonaryRegistration(legacy, name="aortic"),
        PulmonaryRegistration(native, name="aortic"),
    )
    reference, _ = new.register(native["reference_vertices_m"], root)
    np.testing.assert_allclose(reference, native["reference_vertices_m"], atol=1e-12)
    moved = root.copy()
    moved[3] += [0.001, -0.0003, 0.0002]
    old_world, old_cage = old.register(legacy["reference_vertices_m"], moved)
    new_world, new_cage = new.register(native["reference_vertices_m"], moved)
    np.testing.assert_array_equal(old_cage, new_cage)
    np.testing.assert_array_equal(old_world[2:], new_world[2:])
    exact = np.einsum(
        "vk,vkc->vc", native["native_hinge_barycentric"], moved[native["native_hinge_source_nodes"]]
    )
    np.testing.assert_array_equal(new_world[:2], exact)
    assert np.linalg.norm(old_world[:2] - exact) > 1e-5


def test_source_velocity_is_the_derivative_of_the_same_P1_position_map():
    _, native, root = registration_fixture()
    registration = PulmonaryRegistration(native, name="aortic")
    velocity = np.random.default_rng(18).normal(0.0, 0.01, root.shape)
    difference = (
        registration.native_hinge_positions(root + 0.001 * velocity)
        - registration.native_hinge_positions(root)
    ) / 0.001
    np.testing.assert_allclose(
        difference, registration.native_hinge_velocities(velocity), atol=1e-14
    )
    with pytest.raises(ValueError, match="wrong shape"):
        registration.native_hinge_positions(root[:-1])


@pytest.mark.parametrize("bad", ["name", "policy", "scope", "ids", "weights"])
def test_partial_wrong_policy_or_unqualified_phase_registration_is_refused(bad):
    _, native, _ = registration_fixture()
    name = "aortic"
    if bad == "name":
        name = "pulmonary"
    elif bad == "policy":
        native["native_hinge_policy"] = np.asarray("unknown")
    elif bad == "scope":
        metadata = json.loads(str(native["aortic_connected_lumen_provenance_json"]))
        metadata["source_pose"] = {"kind": "deformed_heart_phase"}
        native["aortic_connected_lumen_provenance_json"] = np.asarray(json.dumps(metadata))
    elif bad == "ids":
        native["native_hinge_vertex_ids"] = np.array([0])
    else:
        native["native_hinge_barycentric"][0, 0] = -0.1
    with pytest.raises(ValueError, match=r"native|Native"):
        PulmonaryRegistration(native, name=name)
