"""Shared ventricular frame: septal faces and the long axis of a ventricle."""

import torch
from test_imaging_subvalvular import example

from cardioforger.imaging.scene.ventricle import Ventricle, septal_faces


def test_septal_faces_are_bilateral_and_rotation_translation_invariant():
    # Facing endocardial walls: inward normals point away from the shared wall.
    left = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.02], [0.0, 0.02, 0.0]]], dtype=torch.float64
    )
    right = left[:, [0, 2, 1]].clone()
    right[:, :, 0] += 0.01
    free = left[:, [0, 2, 1]].clone()
    free[:, :, 0] -= 0.04
    assert septal_faces(torch.cat((left, free)), right).tolist() == [True, False]
    assert septal_faces(right, left).tolist() == [True]
    rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=left.dtype)
    shift = torch.tensor([0.12, -0.04, 0.2], dtype=left.dtype)
    assert septal_faces(
        torch.cat((left, free)) @ rotation + shift, right @ rotation + shift
    ).tolist() == [True, False]
    assert not septal_faces(left, right[:0]).any()


def test_frame_of_a_capless_cavity_points_from_its_centre_to_the_far_wall():
    layer, frame = example()
    vertices = torch.as_tensor(frame().positions_m)
    ventricle = Ventricle(layer.parts, "LV", vertices, "RV")
    assert abs(float(ventricle.axis.norm()) - 1) < 1e-12
    assert abs(float(ventricle.septal @ ventricle.axis)) < 1e-9
    # the other ventricle lies at +x: azimuth 0 points toward it
    assert float(ventricle.direction(0.0)[0]) > 0.9
    assert float(torch.dot(ventricle.anterior, ventricle.septal)) < 1e-9
