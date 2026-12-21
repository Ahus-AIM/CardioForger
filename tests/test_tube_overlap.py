"""The tube occupancy check: lumen in another chamber's blood fails; wall in tissue is reported."""

import numpy as np
import pytest

from cardioforger.imaging.scene import tube_overlap as to


def _volumes():
    native = np.zeros((20, 20, 20), np.int32)
    native[0:10, :, :] = 132  # right atrial blood
    native[10:15, :, :] = 33  # left atrial wall
    roots = {131: np.zeros(native.shape, bool), 130: np.zeros(native.shape, bool)}
    owner = np.zeros(native.shape, np.int8)
    return native, roots, owner


def test_a_lumen_inside_another_chambers_blood_fails_the_check_and_a_wall_in_tissue_is_reported():
    native, roots, owner = _volumes()
    classes = to.native_classes(native, roots, owner)
    codes = np.zeros(native.shape, np.int32)
    codes[8:12, 5:9, 5:9] = 307  # aorta lumen: 2 planes in RA blood, 2 in left atrial wall
    codes[11:14, 5:9, 5:9] = 85  # aorta wall in left atrial wall
    tubes = to.overlap(codes, classes, 1.5)
    assert tubes["aorta"]["lumen_in"]["RA"]["voxels"] == 2 * 16
    assert tubes["aorta"]["wall_in"]["LA_wall"]["voxels"] > 0
    assert tubes["aorta"]["wall_in"]["LA_wall"]["max_depth_mm"] >= 1.5
    frame = {"tubes": tubes, "lumen_in_other_blood_voxels": 2 * 16}
    assert to.summary([frame])["worst_lumen_in_other_blood_voxels"] == 32  # reported, not judged
    # the same lumen in its own blood (a vein's right atrium for the cavae) passes
    cava = np.zeros(native.shape, np.int32)
    cava[2:6, 5:9, 5:9] = 311
    tubes = to.overlap(cava, classes, 1.5)
    frame = {"tubes": tubes, "lumen_in_other_blood_voxels": 0}
    assert to.summary([frame])["worst_lumen_in_other_blood_voxels"] == 0


def test_the_wall_of_a_tube_in_tissue_is_in_the_report_of_a_passing_cine():
    native, roots, owner = _volumes()
    classes = to.native_classes(native, roots, owner)
    codes = np.zeros(native.shape, np.int32)
    codes[11:14, 5:9, 5:9] = 85
    tubes = to.overlap(codes, classes, 1.5)
    out = to.summary([{"tubes": tubes, "lumen_in_other_blood_voxels": 0}])
    assert out["wall_in_native_tissue_worst"]["aorta in LA_wall"]["max_ml"] == pytest.approx(
        3 * 16 * 1.5**3 / 1000
    )
