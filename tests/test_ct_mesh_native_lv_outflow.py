from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.components.ct_mesh import labels, native_lv_outflow


@pytest.mark.parametrize("obstacle,expected", [(None, True), ("cold_gap", False), ("wall", False)])
def test_native_aortic_passage_requires_continuous_blood(monkeypatch, obstacle, expected):
    image = np.full((30, 30, 30), 450, dtype=np.float32)
    mask = np.zeros_like(image, dtype=np.uint8)
    mask[8:12, 10:18, 12:18] = labels.Canon.LV
    mask[15:24, 10:18, 12:18] = labels.Canon.AORTA
    mask[8:16, 4:8, 12:18] = labels.Canon.LV_MYO
    image[mask == labels.Canon.LV_MYO] = 90
    if obstacle == "cold_gap":
        image[13, :, :] = 90
    elif obstacle == "wall":
        mask[13, 13, 15] = labels.Canon.LV_MYO
    ct = SimpleNamespace(data=image, affine=np.eye(4), header={"scl_slope": 1, "scl_inter": 0})
    native = SimpleNamespace(data=mask, affine=np.eye(4))
    monkeypatch.setattr(labels, "read_nifti", {"ct": ct, "mask": native}.__getitem__)
    opening = {
        "centre_m": np.array([-14.0, -13, 15]) / 1000,
        "normal": np.array([-1.0, 0, 0]),
        "u": np.array([0.0, 1, 0]),
        "v": np.array([0.0, 0, 1]),
        "hull2d_mm": np.array([[-3.0, -3.0], [3.0, -3.0], [3.0, 3.0], [-3.0, 3.0]]),
    }
    target = SimpleNamespace(h=0.7, orifice=lambda name: opening)
    supported, result = native_lv_outflow.audit(
        target, np.array([[-11.5, -13.0, 15], [-11.5, -6.0, 15]]), "ct", "mask"
    )
    assert supported.tolist() == [expected, False]
    assert result["supported_faces"] == int(expected)
