"""Anatomical annuli: replay port rule and the prepared data version."""

from pathlib import Path

import pytest

from cardioforger.flow.right_heart_geometry import pulmonary_port_mode

DATA = Path(__file__).resolve().parents[1] / "data/main-root7"


def test_pulmonary_port_uses_the_disk_alone_only_when_resolved():
    assert pulmonary_port_mode(209.7e-6)["mode"] == "disk+ring"
    resolved = pulmonary_port_mode(387.5e-6)
    assert resolved["mode"] == "disk"
    assert resolved["disk_voxels_at_1p5_mm"] >= resolved["minimum_voxels_for_disk_alone"]
    assert pulmonary_port_mode(387.5e-6, "disk+ring")["mode"] == "disk+ring"
    with pytest.raises(ValueError, match="Unknown"):
        pulmonary_port_mode(1e-4, "ring")
