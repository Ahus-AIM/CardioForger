"""Continuity of a tube from its chamber to the chest's vessel (synthetic painted raster)."""

import numpy as np

from cardioforger.imaging import parts as mp
from cardioforger.imaging.scene import vessel_continuity as vc

IDS = mp.part_ids()
H = 0.5


def _volume(wall_z=None, pinch=None, end_radius_mm=3.0):
    """A tube of lumen radius 3 mm along z (native mm 10..40, axis at x = y = 10 mm) between the
    chamber's blood (z < 10) and the chest's vessel blood (z >= 40)."""
    n = (40, 40, 120)
    v = np.zeros(n, np.uint16)
    x, y, z = (np.indices(n) + 0.5) * H
    radial = np.hypot(x - 10, y - 10)
    radius = 3.0 + (end_radius_mm - 3.0) * np.clip((z - 10) / 30, 0, 1)
    if pinch:
        radius = np.where((z > pinch[0]) & (z < pinch[1]), pinch[2], radius)
    v[(radial <= 3.0) & (z < 10)] = IDS["lumen:LV"]
    v[(radial <= radius) & (z >= 10) & (z < 40)] = IDS["scene:vessel_lumen"]
    v[(radial <= end_radius_mm) & (z >= 40)] = IDS["scene:fitted_chest_left_blood"]
    if wall_z is not None:
        v[(z > wall_z) & (z < wall_z + 1.0)] = 0
    return v


def _tube(radius_end=3.0):
    path = np.stack([np.full(31, 10.0), np.full(31, 10.0), np.linspace(10, 40, 31)], axis=1)
    return {"t": ("aorta", path, np.linspace(3.0, radius_end, 31))}


def _measure(volume, radius_end=3.0):
    return vc.measure_volume(volume, np.zeros(3), H, _tube(radius_end), IDS)["t"]


def test_a_tube_open_from_its_chamber_to_the_chest_vessel_is_linked_with_a_full_section():
    record = _measure(_volume())
    assert record["chamber_linked"] and record["chest_linked"] and record["flags"] == []
    assert 0.7 < record["min_section_ratio"] <= 1.1


def test_a_wall_across_the_tube_cuts_the_chest_link_and_a_pinch_is_flagged_by_its_ratio():
    cut = _measure(_volume(wall_z=25.0))
    assert cut["chamber_linked"] and not cut["chest_linked"]
    assert "not linked to the chest's vessel blood" in cut["flags"]
    pinched = _measure(_volume(pinch=(20.0, 22.0, 1.0)))
    assert pinched["chest_linked"] and pinched["min_section_ratio"] < vc.RATIO_FLAG
    assert any(f.startswith("section ratio") for f in pinched["flags"])


def test_a_tube_that_tapers_below_a_scene_voxel_is_not_asked_for_the_chest_link():
    record = _measure(_volume(end_radius_mm=1.0), radius_end=1.0)
    assert record["tapers_below_raster"] is True
    chest_gone = _volume(end_radius_mm=1.0)
    chest_gone[:, :, 80:] = 0
    record = _measure(chest_gone, radius_end=1.0)
    assert not record["chest_linked"]
    assert "tapers_below_raster: no chest link asked" in record["flags"]
    assert "not linked to the chest's vessel blood" not in record["flags"]


def test_a_tube_that_does_not_start_at_its_chamber_is_not_chamber_linked():
    volume = _volume()
    volume[volume == IDS["lumen:LV"]] = 0
    record = _measure(volume)
    assert not record["chamber_linked"] and "not linked to the chamber's blood" in record["flags"]


def _record(r_start, r_end, ratio, chest=True, taper=False):
    return {
        "radius_start_mm": r_start,
        "radius_end_mm": r_end,
        "min_section_ratio": ratio,
        "chest_linked": chest,
        "tapers_below_raster": taper,
    }


def test_the_caption_names_tubes_of_radius_two_mm_or_more_with_a_low_ratio_or_a_lost_chest_link():
    block = {
        "phases": [1, 14],
        "frames": [
            {
                "tubes": {
                    "a:cut": _record(7.0, 3.0, 0.0, chest=False),
                    "a:thin": _record(1.0, 1.2, 0.0, chest=False),  # under 2 mm: not named
                    "a:tapering": _record(7.0, 1.0, 0.8, chest=False, taper=True),  # not asked
                    "a:narrow": _record(3.0, 3.0, 0.30),
                    "a:fine": _record(3.0, 3.0, 0.40),
                }
            },
            {"tubes": {n: _record(3.0, 3.0, 0.9) for n in ("a:cut", "a:thin", "a:narrow")}},
        ],
    }
    text = vc.caption_sentence({"a4c": block})
    assert "phases measured: a4c 1, 14" in text
    assert "a:cut (radius up to 7.0 mm; smallest ratio 0.00)" in text
    assert "link to the chest's vessel blood lost in a4c 1" in text
    assert "a:narrow (radius up to 3.0 mm; smallest ratio 0.30): section ratio below" in text
    assert "a:thin" not in text and "a:tapering" not in text and "a:fine" not in text


def test_the_caption_says_so_when_no_tube_is_named():
    block = {"phases": [1], "frames": [{"tubes": {"a:t": _record(3.0, 3.0, 0.9)}}]}
    assert "no tube of nominal lumen radius 2 mm or more" in vc.caption_sentence({"a4c": block})
