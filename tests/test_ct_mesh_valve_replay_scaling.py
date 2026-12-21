"""CPU checks of the scaling rule of ``ct_mesh.valves``."""

import numpy as np
import pytest

from cardioforger.components.ct_mesh import valves


def _valves_dir(tmp_path, disk_mm2):
    directory = tmp_path / "valves"
    (directory / "ring-valves").mkdir(parents=True)
    for name in valves.VALVES:
        np.savez(
            directory / "ring-valves" / f"{name}.npz",
            disk_area_m2=np.float64(disk_mm2[name] * 1e-6),
        )
    return directory


def test_scaled_adjustment_follows_the_annulus(tmp_path):
    reference = {"mitral": 803.0, "tricuspid": 1104.0, "aortic": 440.0, "pulmonary": 486.0}
    same = valves.scaled_adjustment(_valves_dir(tmp_path, reference), size=1.0, tricuspid_depth=1.0)
    # the reference-size tricuspid keeps its design lengths, a size factor scales them
    assert same["tricuspid"]["length_factor"] == pytest.approx(1.0, abs=0.02)
    bigger = valves.scaled_adjustment(
        _valves_dir(tmp_path / "b", {k: 1.21 * v for k, v in reference.items()}), 1.25
    )
    assert bigger["tricuspid"]["length_factor"] == pytest.approx(1.1 * 1.25, abs=0.03)
    assert bigger["mitral"]["template"]["scale"] == pytest.approx(
        0.85 * np.sqrt(1.21 * reference["mitral"] / 825.0), rel=1e-6
    )
    assert bigger["mitral"]["args"] == {"mitral_coaptation_band_m": 0.008}
    # the chord anchors: depth factor and plan ratio pass through, defaults leave them alone
    pulled = valves.scaled_adjustment(
        _valves_dir(tmp_path / "c", reference),
        size=1.0,
        tricuspid_depth=0.6,
        tricuspid_plan_ratio=0.3,
    )
    assert pulled["tricuspid"]["design"]["papillary_depth_m"] == pytest.approx(
        0.6 * same["tricuspid"]["design"]["papillary_depth_m"]
    )
    assert pulled["tricuspid"]["design"]["papillary_plan_ratio"] == 0.3
    assert "papillary_plan_ratio" not in same["tricuspid"]["design"]
    # semilunar heights follow the annulus diameter, not the extra size
    assert bigger["aortic"]["height_factor"] == pytest.approx(
        same["aortic"]["height_factor"] * 1.1, rel=1e-6
    )
    assert set(bigger["aortic"]["spec"]) == {
        "commissure_height_m",
        "free_edge_centre_height_m",
        "coaptation_band_height_m",
    }
