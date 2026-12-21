from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.imaging.mr.cine_tissue_velocity import raster_tissue_velocity
from cardioforger.imaging.volume import RasterVolume, VoxelGrid


def source(saved=True):
    positions = np.array([[0.0, 0, 0], [2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0]])
    frame = SimpleNamespace(
        positions_m=positions,
        velocities_m_s=2 * positions + 1 if saved else None,
        time_s=1.0,
        mesh_identity="mesh",
        source_identity="source",
    )
    grid = VoxelGrid((0.0, 0, 0), 0.2, (2, 1, 1))
    volume = RasterVolume(
        torch.tensor([[[30]], [[101]]], dtype=torch.int32),
        grid,
        1.0,
        "source",
        {},
        elements=(torch.tensor([0]), torch.tensor([0])),
    )
    parts = SimpleNamespace(cells=torch.tensor([[0, 1, 2, 3]]), labels=torch.tensor([30]))
    return volume, parts, frame


def test_affine_velocity_interpolated_blood_preserved():
    volume, parts, frame = source()
    base = torch.full((2, 1, 1, 3), 7.0)
    velocity, metadata = raster_tissue_velocity(volume, parts, frame, base)
    torch.testing.assert_close(velocity[0, 0, 0], torch.tensor([1.2, 1.2, 1.2]))
    torch.testing.assert_close(velocity[1], base[1])
    torch.testing.assert_close(base, torch.full_like(base, 7.0))
    assert metadata["method"] == "saved_solver_nodal_velocity"
    assert metadata["interpolated_voxels"] == 1


def test_explicit_finite_difference_and_missing_source():
    volume, parts, frame = source(False)
    base = torch.zeros((2, 1, 1, 3))
    with pytest.raises(ValueError, match="explicit adjacent"):
        raster_tissue_velocity(volume, parts, frame, base)
    previous = SimpleNamespace(**vars(frame))
    previous.time_s = 0.9
    previous.positions_m = frame.positions_m - np.array([0.01, 0.02, 0.03])
    velocity, metadata = raster_tissue_velocity(volume, parts, frame, base, previous_frame=previous)
    torch.testing.assert_close(velocity[0, 0, 0], torch.tensor([0.1, 0.2, 0.3]))
    assert metadata["method"] == "nodal_position_finite_difference"


def test_missing_tracked_ownership_fails():
    volume, parts, frame = source()
    volume.elements = None
    with pytest.raises(ValueError, match="element_labels"):
        raster_tissue_velocity(volume, parts, frame, torch.zeros((2, 1, 1, 3)))


def test_declared_native_fat_partition_follows_owner_but_external_fat_does_not():
    volume, parts, frame = source()
    volume.part_id[:] = 2001
    volume.native_replacement_labels = (2001,)
    base = torch.zeros((2, 1, 1, 3))
    velocity, metadata = raster_tissue_velocity(volume, parts, frame, base)
    torch.testing.assert_close(velocity[0, 0, 0], torch.tensor([1.2, 1.2, 1.2]))
    torch.testing.assert_close(velocity[1], base[1])
    assert metadata["native_replacement_labels"] == [2001]


def test_biventricular_shared_tissue_ids_do_not_overwrite_the_other_ventricles_velocity():
    from cardioforger.imaging.mr.cine_history_source import _attached_tissue_velocity
    from cardioforger.imaging.parts import part_ids

    centres = torch.tensor([[0.0, 0, 0], [1.0, 0, 0]]).reshape(2, 1, 1, 3)
    part_id = torch.full((2, 1, 1), part_ids()["scene:papillary_muscle"])
    velocity = torch.zeros_like(centres)
    frame = SimpleNamespace(time_s=1.0)
    layers = [
        SimpleNamespace(
            name="mitral_subvalvular" if owner == 0 else "tricuspid_subvalvular",
            part_names=("scene:papillary_muscle",),
            solid_occupancy=lambda p, f, owner=owner: p[..., 0] == owner,
            velocity_m_s=lambda p, *_, owner=owner: torch.full_like(p, 1.0 + owner * 6),
        )
        for owner in range(2)
    ]
    meta = _attached_tissue_velocity(layers, part_id, centres, frame, None, None, velocity)
    torch.testing.assert_close(velocity[:, 0, 0, 0], torch.tensor([1.0, 7.0]))
    assert meta["subvalvular"]["voxels"] == meta["tricuspid_subvalvular"]["voxels"] == 1


def test_atrial_muscle_a_layer_owns_outside_the_mesh_needs_the_declaration_and_keeps_its_velocity():
    volume, parts, frame = source()
    volume.part_id[1, 0, 0] = 32  # painted native muscle without a tracked owner
    base = torch.full((2, 1, 1, 3), 7.0)
    with pytest.raises(ValueError, match="does not cover every native myocardial voxel"):
        raster_tissue_velocity(volume, parts, frame, base)
    volume.layer_owned_myocardium = True
    velocity, metadata = raster_tissue_velocity(volume, parts, frame, base)
    torch.testing.assert_close(velocity[1], base[1])  # no motion is invented for it
    assert metadata["layer_owned_myocardial_voxels_without_tracked_motion"] == 1
    torch.testing.assert_close(velocity[0, 0, 0], torch.tensor([1.2, 1.2, 1.2]))
