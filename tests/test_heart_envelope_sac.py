"""The sac content inside the heart envelope: assigned by the layer, not foreign to the check."""

from types import SimpleNamespace

import numpy as np
import torch

from cardioforger.imaging import parts as mp
from cardioforger.imaging.scene import anatomy_layered as al
from cardioforger.imaging.scene import heart_envelope as he

MEDIASTINUM = mp.part_ids()["scene:fitted_chest:Mediastinum"]


def _heart_with_a_hole():
    native = np.zeros((14, 14, 14), np.int32)
    native[2:12, 2:12, 2:12] = 30
    native[6:8, 6:8, 6:8] = 0  # a hole of the raster inside the heart
    return native


def test_a_chest_class_inside_the_envelope_is_foreign_the_sac_content_is_not():
    native = _heart_with_a_hole()
    owned = he.heart_owned_table(mp.part_ids())
    painted = native.copy()
    painted[native == 0] = MEDIASTINUM
    painted[6:8, 6:8, 6:8] = MEDIASTINUM
    out = he.measure(native, painted, 0.0015, owned)
    assert out["foreign_voxels"] == 8 and out["foreign_by_class"] == {str(MEDIASTINUM): 8}
    # an isolated pocket of fluid in the heart is foreign: it touches no sac outside the envelope
    painted[6:8, 6:8, 6:8] = 2002
    assert he.measure(native, painted, 0.0015, owned)["foreign_voxels"] == 8
    # a recess the raster closes, fluid connected through sac content to the sac outside, is not
    # (a channel of fluid from the pocket to outside the heart)
    painted[6:8, 6:8, 0:6] = 2002
    assert he.measure(native, painted, 0.0015, owned)["foreign_voxels"] == 0


def _layer():
    layer = SimpleNamespace(
        scene=SimpleNamespace(pericardium=object()),
        native_root_lumen_volume=lambda grid, frame: None,
        plane_support=None,
    )
    layer._fill_sac_content = lambda painted, inside: al.LayeredAnatomyLayer._fill_sac_content(
        layer, painted, inside
    )
    return layer


def test_a_gap_the_layers_leave_inside_the_envelope_takes_the_nearer_sac_layer():
    native = _heart_with_a_hole()
    painted = np.where(native > 0, 30, MEDIASTINUM).astype(np.int32)
    painted[3:5, 3:5, 3:5] = 2001  # fat near one corner of the hole's side
    painted[8:11, 8:11, 8:14] = 2002  # fluid near the other, reaching out of the heart
    painted[6, 6, 6] = MEDIASTINUM
    painted[7, 7, 7] = MEDIASTINUM
    grid = SimpleNamespace(axis_aligned=True)
    got = al.LayeredAnatomyLayer._sac_content_in_envelope(
        _layer(), torch.as_tensor(native), torch.as_tensor(painted), grid, None
    ).numpy()
    assert got[6, 6, 6] == 2001  # nearer the fat
    assert got[7, 7, 7] == 2002  # nearer the fluid
    # outside the envelope the chest stays the chest
    assert got[0, 0, 0] == MEDIASTINUM
    # a rotated grid is left alone
    same = al.LayeredAnatomyLayer._sac_content_in_envelope(
        _layer(),
        torch.as_tensor(native),
        torch.as_tensor(painted),
        SimpleNamespace(axis_aligned=False),
        None,
    )
    assert (same.numpy() == painted).all()


def test_a_gap_that_would_be_an_isolated_pocket_of_fluid_is_fat():
    native = _heart_with_a_hole()
    painted = np.where(native > 0, 30, MEDIASTINUM).astype(np.int32)
    painted[0:2, 0:2, 0:2] = 2002  # fluid only outside the heart, far from the gap
    painted[6, 6, 6] = MEDIASTINUM
    grid = SimpleNamespace(axis_aligned=True)
    got = al.LayeredAnatomyLayer._sac_content_in_envelope(
        _layer(), torch.as_tensor(native), torch.as_tensor(painted), grid, None
    ).numpy()
    assert (
        got[6, 6, 6] == 2001
    )  # the nearer layer is the fluid, but a pocket of it would be foreign


def _coarse_case():
    spacing, shape = 0.0015, (14, 14, 14)
    foreign = np.zeros(shape, bool)
    foreign[7, 7, 7] = True
    inside = np.zeros(shape, bool)
    inside[3:11, 3:11, 3:11] = True
    return spacing, foreign, inside


def _fine_painter(spacing, kind):
    """A fine repaint of the box: a heart block over the coarse voxels 3 to 10, and in the cell of
    the candidate voxel (7, 7, 7): ``"channel"`` fluid in the cell and along +x out of the heart,
    ``"pocket"`` fluid in the cell only, ``"heart"`` heart class only, ``"chest"`` a chest class."""

    def paint(origin, step, shape):
        pts = np.asarray(origin) + (np.indices(shape).reshape(3, -1).T + 0.5) * step
        cell = np.floor(pts / spacing).astype(int)
        block = ((cell >= 3) & (cell <= 10)).all(1)
        in_cell = (cell == 7).all(1)
        along = (cell[:, 0] >= 7) & (cell[:, 1] == 7) & (cell[:, 2] == 7)
        native = np.where(block, 30, 0).astype(np.int32)
        painted = native.copy()
        if kind == "channel":
            painted[along] = 2002
        elif kind == "pocket":
            painted[in_cell] = 2002
        elif kind == "chest":
            painted[in_cell] = MEDIASTINUM
        return native.reshape(shape), painted.reshape(shape)

    return paint


def test_a_candidate_pocket_connected_to_the_sac_at_the_fine_raster_is_resolved():
    spacing, foreign, inside = _coarse_case()
    owned = he.heart_owned_table(mp.part_ids())
    kept = he.refine_pockets(
        foreign, inside, spacing, (0.0, 0.0, 0.0), _fine_painter(spacing, "channel"), owned
    )
    assert not kept.any()


def test_a_candidate_pocket_that_is_isolated_at_the_fine_raster_too_stays_foreign():
    spacing, foreign, inside = _coarse_case()
    owned = he.heart_owned_table(mp.part_ids())
    kept = he.refine_pockets(
        foreign, inside, spacing, (0.0, 0.0, 0.0), _fine_painter(spacing, "pocket"), owned
    )
    assert kept[7, 7, 7] and kept.sum() == 1


def test_a_candidate_painted_with_heart_classes_at_the_fine_raster_is_resolved_chest_stays():
    spacing, foreign, inside = _coarse_case()
    owned = he.heart_owned_table(mp.part_ids())
    heart = _fine_painter(spacing, "heart")
    assert not he.refine_pockets(foreign, inside, spacing, (0, 0, 0), heart, owned).any()
    chest = _fine_painter(spacing, "chest")
    assert he.refine_pockets(foreign, inside, spacing, (0, 0, 0), chest, owned).any()


def test_measure_hands_its_candidates_to_the_refinement():
    native = _heart_with_a_hole()
    owned = he.heart_owned_table(mp.part_ids())
    painted = native.copy()
    painted[6:8, 6:8, 6:8] = 2002
    assert he.measure(native, painted, 0.0015, owned)["foreign_voxels"] == 8
    seen = []

    def refine(foreign, inside):
        seen.append(int(foreign.sum()))
        return np.zeros_like(foreign)

    assert he.measure(native, painted, 0.0015, owned, refine=refine)["foreign_voxels"] == 0
    assert seen == [8]
