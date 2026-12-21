"""Pericardium reference envelopes preserve class identity and thin films."""

import numpy as np
import pytest

from cardioforger.anatomy.pericardium import (
    ContinuousEnvelope,
    ReferenceSpec,
    build_reference,
)


def test_continuous_fluid_survives_below_voxel_spacing_and_protected_tissue_is_exact():
    shape = (8, 4, 4)
    base = np.full(shape, 100, np.uint16)
    base[0] = 1030
    eligible = base == 100
    level = (np.indices(shape)[0] - 3.2).astype(np.float32)
    model = ContinuousEnvelope(
        base,
        eligible,
        level,
        np.ones(shape, np.float32),
        np.zeros(3),
        1.0,
        0.2,
        ReferenceSpec(fluid_volume_ml=0.01),
    )
    assert model.query(np.array([[3.1, 1, 1], [3.25, 1, 1], [3.5, 1, 1]])).tolist() == [
        2001,
        2002,
        2003,
    ]
    assert model.query(np.array([[0, 1, 1]]))[0] == 1030
    assert model.query(np.array([[-1, 1, 1]]))[0] == 65535
    # Uniform 0.2 mm film occupies no center in this phase, yet point queries see it.
    assert 2002 not in model.query(np.indices(shape).reshape(3, -1).T)


def test_reference_replaces_old_rinds_but_keeps_native_organs_and_attachment():
    field = np.full((28, 28, 28), 100, np.uint16)
    field[10:18, 10:18, 10:18] = 1030
    field[6, 6, 6] = 2003  # detached old sac must disappear, not survive by copy
    field[7, 7, 7] = 2004
    field[8, 8, 8] = 2005
    field[9, 12, 12] = 70  # nearby CT liver is protected
    field[22, 14, 14] = 1038  # numerical blood proxy is not a new sac-envelope seed
    points = np.argwhere(field == 1030)
    restored = np.full_like(field, 63)
    _, result, report = build_reference(
        field,
        1.0,
        points,
        np.ones(len(points)),
        [100],
        restored,
        ReferenceSpec(fluid_volume_ml=0.5, closing_mm=0),
    )
    assert result[6, 6, 6] != 2003 and result[7, 7, 7] != 2004
    assert result[8, 8, 8] == 2005 and result[9, 12, 12] == 70
    assert result[22, 14, 14] == 1038 and result[23, 14, 14] == 100
    np.testing.assert_array_equal(result[field == 1030], field[field == 1030])
    assert report["protected_voxels_changed"] == 0
    assert abs(report["occupied_fraction_volume_ml"]["2002"] - 0.5) < 0.05


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_continuous_owner_roundtrip_and_rigid_pose_are_identical(tmp_path, device):
    from dataclasses import replace

    import torch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    shape = (8, 8, 8)
    owner = ContinuousEnvelope(
        np.full(shape, 100, np.uint16),
        np.ones(shape, bool),
        (np.indices(shape)[0] - 3.2).astype(np.float32),
        np.ones(shape, np.float32),
        np.zeros(3),
        1.0,
        0.2,
        ReferenceSpec(fluid_volume_ml=0.01),
    )
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    centre = np.full(3, 3.5)
    posed = replace(owner, query_matrix=rotation, query_offset=centre - centre @ rotation)
    rng = np.random.default_rng(184)
    points = rng.uniform(0.1, 6.9, (2000, 3))
    moved = (points - centre) @ rotation.T + centre
    np.testing.assert_array_equal(owner.query(points), posed.query(moved))
    np.testing.assert_array_equal(
        posed.query(moved), posed.torch_query(torch.tensor(moved, device=device)).cpu().numpy()
    )
    path = tmp_path / "owner.npz"
    posed.save(path)
    np.testing.assert_array_equal(posed.query(moved), ContinuousEnvelope.load(path).query(moved))
    # Threshold checks retain a declared0.1um margin; interpolation precision
    # is not claimed to make exact floating-point ties physically meaningful.
    boundaries = np.array([3.2, 3.4, 4.3])
    near = np.column_stack(
        (np.repeat(boundaries, 2) + np.tile([-1e-4, 1e-4], 3), np.full(6, 3.0), np.full(6, 3.0))
    )
    near_moved = (near - centre) @ rotation.T + centre
    np.testing.assert_array_equal(
        owner.query(near), posed.torch_query(torch.tensor(near_moved, device=device)).cpu().numpy()
    )


def test_us_restoration_keeps_stationary_mediastinum_in_its_own_source_frame():
    from cardioforger.anatomy.gaussian_chest import GaussianChest
    from cardioforger.anatomy.pericardium_prepare import restore

    source = np.full((30, 30, 30), 1030, np.uint16)
    source[:4] = 63
    source[16:18, 12:18, 12:18] = 100
    field = source.copy()
    field[14:16, 14:16, 14:16] = 2001
    movement = GaussianChest(np.array([15.0, 15, 15]), np.array([5.0, 0, 0]), 100.0)
    restored, inferred, distance, report = restore(
        field,
        source,
        [63],
        origin=np.zeros(3),
        spacing=1.0,
        movement=movement,
        stationary_ids=[100],
    )
    assert (restored[14:16, 14:16, 14:16] == 100).all()
    assert report["stationary_source_continuation_voxels"] == 8
    assert distance[inferred].max() <= 2
    np.testing.assert_array_equal(restored[~inferred], field[~inferred])


@pytest.mark.parametrize("shift", [100.0, -100.0])
def test_restoration_mapped_off_the_source_grid_is_refused_by_the_coverage_check(shift):
    from types import SimpleNamespace

    from cardioforger.anatomy.pericardium_prepare import restore

    source = np.full((12, 12, 12), 98, np.uint16)
    field = source.copy()
    field[4:8, 4:8, 4:8] = 2003
    away = SimpleNamespace(inverse=lambda points: points + np.array([shift, 0.0, 0.0]))
    with pytest.raises(ValueError, match="source material coverage"):
        restore(field, source, [98], origin=np.zeros(3), spacing=1.0, movement=away)
