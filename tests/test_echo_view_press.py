import numpy as np
import pytest

from cardioforger.components import echo_view_planes as ev
from cardioforger.components import echo_view_press as ep

PARTS = {
    "30": {"name": "30", "role": "myocardium"},
    "3030": {"name": "scene:fitted_chest:Liver", "role": "liver"},
    "3040": {"name": "scene:fitted_chest:Muscle (other)", "role": "muscle"},
    "3050": {"name": "scene:fitted_chest:Subcutaneous tissue", "role": "fat"},
    "3060": {"name": "scene:rib", "role": "rib"},
    "3070": {"name": "scene:fitted_chest:Heart (fitted)", "role": "soft_tissue"},
    "3080": {"name": "scene:fitted_chest:Air", "role": "air"},
}


class Slab:
    """A chest of layers along +z: air below 0, fat 0-20 mm, rib 20-25 mm, muscle 25-60 mm,
    liver 60-80 mm, the chest's heart beyond; the painted heart (id 30) beyond 80 mm."""

    parts = PARTS

    def chest_ids(self, points):
        z = np.asarray(points, float)[..., 2]
        return np.select(
            [z < 0, z < 0.02, z < 0.025, z < 0.06, z < 0.08], [3080, 3050, 3060, 3040, 3030], 3070
        )

    def ids(self, phase, points):
        z = np.asarray(points, float)[..., 2]
        return np.where(z >= 0.08, 30, self.chest_ids(points))


def probe(origin_z):
    return ev.Probe(np.array([0, 0, origin_z]), np.array([0.0, 0, 1]), np.array([1.0, 0, 0]),
                    0.1, 60.0)  # fmt: skip


def test_preimage_inverts_the_press():
    press = ep.TissuePress(0.05, np.zeros(3), np.array([0.0, 0, 1]))
    x = np.array([[0.01, 0.02, 0.03], [0.0, 0.0, 0.1]])
    g = np.exp(-((x - press.skin) ** 2).sum(-1) / (2 * ep.SIGMA_M**2))
    y = x + press.depth_m * g[:, None] * press.axis
    assert np.allclose(press.preimage(y), x, atol=1e-6)


def test_press_stops_short_of_the_liver_and_the_probe_rests_on_skin():
    q = Slab()
    info = {"probe_pressed_in_mm": 70.0}
    moved, press = ep.press_pose(q, probe(0.07), info)
    assert press.depth_m == pytest.approx(0.05, abs=1e-3)  # liver at 60 mm, 10 mm residual
    assert moved.origin[2] == pytest.approx(0.05, abs=1e-3)
    assert info["tissue_press"]["asked_mm"] == 70.0


def test_no_press_asked_leaves_the_probe():
    p = probe(0.0)
    assert ep.press_pose(Slab(), p, {}) == (p, None)


def test_deformed_labels_keep_heart_and_skeleton_and_pull_tissue_in():
    q = Slab()
    press = ep.TissuePress(0.05, np.zeros(3), np.array([0.0, 0, 1]))
    p = probe(0.05)
    z0, spacing = 0.0, 0.001
    zs = z0 + (np.arange(40) + 0.5) * spacing  # 0..40 mm below the probe face, i.e. 50..90 mm
    labels = np.asarray(q.ids(0, p.origin + zs[:, None] * p.axis), np.uint16)[None, None]
    labels[0, 0, 0] = 3060  # a painted rib stays where it is
    out = ep.deform_labels(q, labels.copy(), 0.0, z0, spacing, [p], press)[0, 0]
    assert out[0] == 3060
    assert out[1] == 3050  # fat of the skin pulled in to the probe face
    assert (out[zs + 0.05 >= 0.08] == 30).all()  # the painted heart does not move
    assert ev.OUTSIDE not in out
