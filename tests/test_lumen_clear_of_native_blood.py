"""Blood of the two circuits is never adjacent: a tube's lumen against the heart's own blood too."""

from types import SimpleNamespace

import numpy as np
import torch

from cardioforger.anatomy import vessel_sdf as sdf
from cardioforger.imaging import parts as mp
from cardioforger.imaging.scene import anatomy_layered as al
from cardioforger.imaging.scene import circuits

WALL = mp.part_ids()["scene:vessel_wall"]


def _layer(system="svc"):
    table = torch.zeros(2000, dtype=torch.int32)
    for code in sdf.WALL_CODE:
        table[int(code)] = WALL
    system_index = sdf.SYSTEMS.index(system)

    def classify(chest):
        code = torch.full((len(chest),), int(sdf.LUMEN_CODE[system_index]), dtype=torch.int32)
        return code, torch.full((len(chest),), system_index, dtype=torch.int8)

    return SimpleNamespace(
        NATIVE_BLOOD=al.LayeredAnatomyLayer.NATIVE_BLOOD,
        scene=SimpleNamespace(
            vessels=object(), transform=SimpleNamespace(to_chest=lambda x, device: x)
        ),
        device="cpu",
        _code_to_part=table,
        _frame_positions=lambda frame: None,
        vessel_scene=lambda positions: SimpleNamespace(classify=classify),
    )


def _grid(shape, spacing):
    def indexed_centres(index):
        n = torch.as_tensor(shape)
        i = torch.stack((index // (n[1] * n[2]), (index // n[2]) % n[1], index % n[2]), -1)
        return (i.double() + 0.5) * spacing

    return SimpleNamespace(
        axis_aligned=True, spacing_m=spacing, shape=shape, indexed_centres=indexed_centres
    )


def _faces(volume, left, right):
    return circuits.face_pairs(volume.astype(np.int32), left, right)["faces"]


def _scene():
    """Native left ventricle blood (131) in the half x < 8 and a right-circuit tube lumen (2831)
    painted into the background beside it: a block of lumen in contact with the native blood."""
    shape = (16, 12, 12)
    opened = np.zeros(shape, np.int32)
    opened[:8] = 131
    painted = opened.copy()
    painted[8:, 3:9, 3:9] = 2831
    return shape, opened, painted


def test_a_tube_lumen_against_native_blood_of_the_other_circuit_is_made_wall():
    shape, opened, painted = _scene()
    assert _faces(painted, {131}, {2831}) > 0  # without the rule the bloods share faces
    out = al.LayeredAnatomyLayer._lumen_clear_of_native_blood(
        _layer(), torch.as_tensor(opened), torch.as_tensor(painted), _grid(shape, 0.0005), None
    ).numpy()
    assert _faces(out, {131}, {2831}) == 0
    walls = out == WALL
    assert walls.any() and set(np.unique(np.nonzero(walls)[0])) == {8, 9}  # two voxels (1.0 mm)
    assert (out[:8] == 131).all()  # the native side is never changed
    assert (out[10:, 3:9, 3:9] == 2831).all()  # lumen farther than the margin stays lumen


def test_a_left_lumen_beside_native_right_blood_likewise_and_the_same_circuit_is_left_alone():
    shape, opened, painted = _scene()
    opened[:8], painted[:8] = 132, 132  # native right atrium blood
    painted[8:, 3:9, 3:9] = 2830  # a left-circuit lumen beside it
    out = al.LayeredAnatomyLayer._lumen_clear_of_native_blood(
        _layer("aorta"),
        torch.as_tensor(opened),
        torch.as_tensor(painted),
        _grid(shape, 0.0005),
        None,
    ).numpy()
    assert (out == WALL).any() and _faces(out, {2830}, {132}) == 0
    opened[:8], painted[:8] = 131, 131  # native left blood against a left lumen: the same circuit
    same = al.LayeredAnatomyLayer._lumen_clear_of_native_blood(
        _layer("aorta"),
        torch.as_tensor(opened),
        torch.as_tensor(painted),
        _grid(shape, 0.0005),
        None,
    ).numpy()
    assert (same == painted).all()


def test_a_voxel_coarser_than_the_margin_changes_nothing_and_no_contact_changes_nothing():
    shape, opened, painted = _scene()
    layer = _layer()
    coarse = al.LayeredAnatomyLayer._lumen_clear_of_native_blood(
        layer, torch.as_tensor(opened), torch.as_tensor(painted), _grid(shape, 0.0015), None
    ).numpy()
    assert (coarse == painted).all()  # 1.5 mm voxels: a wall thinner than a voxel is not resolved
    apart = painted.copy()
    apart[8:11] = opened[8:11]  # three voxels of background between the bloods
    apart[11:, 3:9, 3:9] = 2831
    out = al.LayeredAnatomyLayer._lumen_clear_of_native_blood(
        layer, torch.as_tensor(opened), torch.as_tensor(apart), _grid(shape, 0.0005), None
    ).numpy()
    assert (out == apart).all()


def _two_tubes(split):
    """A layer whose vessel scene is an aorta lumen for x < ``split`` voxels and a pulmonary vein
    lumen from there on (the pulmonary vein is a left-circuit system, so ``right`` below is the
    superior vena cava)."""
    table = torch.zeros(2000, dtype=torch.int32)
    for code in sdf.WALL_CODE:
        table[int(code)] = WALL
    left, right = sdf.SYSTEMS.index("aorta"), sdf.SYSTEMS.index("svc")

    def classify(chest):
        is_left = chest[:, 0] < split * 0.0005
        system = torch.where(is_left, left, right)
        code = torch.as_tensor(sdf.LUMEN_CODE)[system]
        return code.to(torch.int32), system.to(torch.int8)

    layer = _layer()
    layer._code_to_part = table
    layer.vessel_scene = lambda positions: SimpleNamespace(classify=classify)
    return layer


def test_two_tube_lumens_that_meet_on_the_raster_get_a_wall_between_them():
    # an aorta lumen and the lumen of a thin caval sliver that the cut of a replaced body leaves
    # against it: no distance field sees one from the other, the raster has a face
    shape = (16, 12, 12)
    opened = np.zeros(shape, np.int32)
    painted = opened.copy()
    painted[:8, 3:9, 3:9] = 2830
    painted[8:, 3:9, 3:9] = 2831
    assert _faces(painted, {2830}, {2831}) == 36
    out = al.LayeredAnatomyLayer._lumen_clear_of_native_blood(
        _two_tubes(8), torch.as_tensor(opened), torch.as_tensor(painted), _grid(shape, 0.0005), None
    ).numpy()
    assert _faces(out, {2830}, {2831}) == 0
    walls = np.nonzero(out == WALL)[0]
    assert set(walls) == {6, 7, 8, 9}  # two voxels (1.0 mm) of each lumen become wall
    assert (out[:6, 3:9, 3:9] == 2830).all() and (out[10:, 3:9, 3:9] == 2831).all()


def test_tube_lumens_of_one_circuit_or_a_voxel_apart_are_left_alone():
    shape = (16, 12, 12)
    opened = np.zeros(shape, np.int32)
    same = opened.copy()
    same[:8, 3:9, 3:9] = 2830
    same[8:, 3:9, 3:9] = 2830  # the same circuit on both sides of the split
    out = al.LayeredAnatomyLayer._lumen_clear_of_native_blood(
        _two_tubes(8), torch.as_tensor(opened), torch.as_tensor(same), _grid(shape, 0.0005), None
    ).numpy()
    assert (out == same).all()
    apart = opened.copy()
    apart[:6, 3:9, 3:9] = 2830
    apart[9:, 3:9, 3:9] = 2831  # three voxels (1.5 mm) of background between the lumens
    out = al.LayeredAnatomyLayer._lumen_clear_of_native_blood(
        _two_tubes(6), torch.as_tensor(opened), torch.as_tensor(apart), _grid(shape, 0.0005), None
    ).numpy()
    assert (out == apart).all()
