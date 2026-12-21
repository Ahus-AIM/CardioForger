import numpy as np
import pytest
import torch

from cardioforger.valves.native_surface_bindings import NativeSurfaceBindings


def fixture():
    source = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    points = np.array([[0.4, 0.3, 0.02], [2.2, 0.1, -0.03]])
    return (
        source,
        points,
        NativeSurfaceBindings.prepare(
            source, np.array([[0, 1, 2]]), points, rationale="explicit test source wall"
        ),
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_rigid_covariance_and_rotating_offset_velocity(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable for explicit native support parity check")
    source, points, binding = fixture()
    runtime = binding.device(device=device, reference_source_nodes_m=source)
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    translation = np.array([0.2, -0.1, 2.0])
    pose = torch.tensor(source @ rotation.T + translation, device=device)
    result = runtime.kinematics(pose)
    np.testing.assert_allclose(result.cpu().numpy(), points @ rotation.T + translation, atol=1e-14)
    omega = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64, device=device)
    rate = torch.linalg.cross(
        omega.expand_as(pose), pose - torch.tensor(translation, device=device)
    )
    actual_position, actual_rate = runtime.kinematics(pose, rate)
    expected = torch.linalg.cross(
        omega.expand_as(actual_position), actual_position - torch.tensor(translation, device=device)
    )
    torch.testing.assert_close(actual_rate, expected, rtol=1e-12, atol=1e-14)


def test_face_strain_chain_rule_and_reference_identity():
    source, _, binding = fixture()
    runtime = binding.device(device="cpu", reference_source_nodes_m=source)
    pose = torch.tensor(source)
    rate = torch.tensor(
        [[0.01, 0.02, -0.01], [0.03, -0.01, 0.02], [0.02, 0.01, 0.04]], dtype=torch.float64
    )
    position, velocity = runtime.kinematics(pose, rate)
    eps = 1e-5
    finite_difference = (
        runtime.kinematics(pose + eps * rate) - runtime.kinematics(pose - eps * rate)
    ) / (2 * eps)
    torch.testing.assert_close(velocity, finite_difference, rtol=1e-8, atol=1e-10)
    assert torch.isfinite(position).all()
    with pytest.raises(ValueError, match="identity"):
        binding.device(device="cpu", reference_source_nodes_m=source + 0.01)
    restored = NativeSurfaceBindings.from_arrays(binding.export_arrays())
    assert restored.fingerprint == binding.fingerprint
    corrupt = binding.export_arrays()
    corrupt["offset_coordinates"][0, 2] += 0.001
    with pytest.raises(ValueError, match="fingerprint"):
        NativeSurfaceBindings.from_arrays(corrupt)


def test_root_foot_binding_moves_independently_of_annulus():
    source = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
        ]
    )
    points = np.array([[0.2, 0.2, 0.01], [10.2, 0.2, 1.0]])
    feet = np.array([[0.2, 0.2, 0.0], [10.0, 0.0, 0.0]])
    binding = NativeSurfaceBindings.prepare(
        source,
        np.array([[0, 1, 2], [3, 4, 5]]),
        points,
        support_points_m=feet,
        rationale="separate root proxy fixture",
    )
    runtime = binding.device(device="cpu", reference_source_nodes_m=source)
    pose = torch.tensor(source)
    initial = runtime.kinematics(pose)
    pose[3:, 2] += 0.1
    current = runtime.kinematics(pose)
    torch.testing.assert_close(current[0], initial[0])
    torch.testing.assert_close(
        current[1] - initial[1], torch.tensor([0.0, 0.0, 0.1], dtype=torch.float64)
    )
