"""Full-aperture probe contact in the US pose audit: synthetic skin and the v1 default poses."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_us_pose_sampler import SHAPE, SKIN_Z, SyntheticModel

from cardioforger.imaging.us import pose_sampler as ps

FACE = ps.FaceSpec(14.4, 14.7)


class ShapedSkin(SyntheticModel):
    """The synthetic body with its skin replaced by ``skin_z(x, y)``; tissue at z >= skin."""

    def __init__(self, skin_z, ridge=None):
        super().__init__()
        x, y, z = np.ogrid[: SHAPE[0], : SHAPE[1], : SHAPE[2]]
        body = z >= skin_z(x, y)
        keep = self.array >= 1000  # heart
        keep |= (self.array == 5) | (self.array == 63)
        volume = np.where(body, np.where(self.array == 0, 103, self.array), 0).astype(np.uint16)
        volume[keep & (z >= SKIN_Z)] = self.array[keep & (z >= SKIN_Z)]
        if ridge is not None:
            volume[ridge] = 103
        self.array = volume


def sampler_for(model, **kwargs):
    return ps.PoseSampler(model, model.arrays(), depth_mm=150.0, nominal_inward_mm=0.0, **kwargs)


def pose_at(z, *, inward=0.0, axis=(0.0, 0.0, 1.0), lateral=(1.0, 0.0, 0.0)):
    contact = np.array([100.0, 100.0, z])
    axis = ps.unit(axis)
    return ps.Pose(
        contact + inward * axis, axis, ps.orthogonal(lateral, axis), contact + 50 * axis, contact
    )


def contact(sampler, pose):
    return sampler.face_contact(pose)


def test_face_spec_footprint_follows_array_and_lens():
    protocol = {
        "array": {
            "elements": 96,
            "pitch_m": 0.0003,
            "center_frequency_hz": 2.0e6,
            "elevation_focus_m": 0.12,
            "elevation_waist_m": 0.002,
        },
        "medium": {"speed_of_sound_m_s": 1540.0},
    }
    face = ps.FaceSpec.from_protocol(protocol)
    assert face.lateral_half_mm == pytest.approx(14.4)
    assert face.elevation_half_mm == pytest.approx(0.77e-3 * 0.12 / (np.pi * 0.002) * 1e3, rel=1e-9)
    assert face.tolerance_mm == 1.0  # the central-ray contact tolerance
    a, b = face.grid()
    assert abs(a).max() == pytest.approx(14.4) and abs(b).max() == pytest.approx(14.7, abs=0.05)
    assert len(a) == len(b) and (abs(a) < 1e-9).any() and (abs(b) < 1e-9).any()


def test_flat_skin_in_contact_floating_and_pressed():
    sampler = sampler_for(SyntheticModel(), face=FACE)
    on = contact(sampler, pose_at(SKIN_Z))
    assert on["within_tolerance"] and on["max_air_path_mm"] <= 0.25
    assert on["face_to_skin_tilt_deg"] == pytest.approx(0.0, abs=0.5)
    pressed = contact(sampler, pose_at(SKIN_Z, inward=6.0))
    assert pressed["within_tolerance"] and pressed["max_air_path_mm"] == 0.0
    assert pressed["max_pressed_mm"] == pytest.approx(
        6.0, abs=0.9
    )  # voxel centers put the skin at 19.5
    assert pressed["fraction_in_air"] == 0.0
    floating = contact(sampler, pose_at(SKIN_Z, inward=-3.0))
    assert not floating["within_tolerance"]
    assert floating["max_air_path_mm"] == pytest.approx(3.0, abs=0.9)
    assert floating["fraction_gap_over_tolerance"] == 1.0


def test_tilted_skin_gap_and_tilt_follow_the_slope():
    degrees = 10.0
    slope = np.tan(np.radians(degrees))
    model = ShapedSkin(lambda x, y: SKIN_Z + slope * (x - 100.0))
    sampler = sampler_for(model, face=FACE)
    pose = pose_at(SKIN_Z)  # face plane flat at z=20, lateral along x
    record = contact(sampler, pose)
    assert record["max_air_path_mm"] == pytest.approx(slope * 14.4, abs=0.6)  # 2.5 mm at one edge
    assert not record["within_tolerance"]
    assert record["face_to_skin_tilt_lateral_deg"] == pytest.approx(degrees, abs=1.5)
    assert abs(record["face_to_skin_tilt_elevation_deg"]) < 1.0
    # Aligning the face with the skin plane restores contact.
    normal = ps.unit([-slope, 0.0, 1.0])
    aligned = pose_at(SKIN_Z, axis=normal)
    assert contact(sampler, aligned)["face_to_skin_tilt_deg"] < 1.5
    # Elevation slope is measured on the elevation axis.
    along_y = ShapedSkin(lambda x, y: SKIN_Z + slope * (y - 100.0))
    other = contact(sampler_for(along_y, face=FACE), pose)
    assert other["face_to_skin_tilt_elevation_deg"] == pytest.approx(degrees, abs=1.5)
    assert abs(other["face_to_skin_tilt_lateral_deg"]) < 1.0


def test_curved_skin_leaves_air_at_the_rim_not_the_centre():
    c = 0.0145  # mm per mm^2: 3 mm of air at the lateral edge of the array
    model = ShapedSkin(lambda x, y: SKIN_Z + c * ((x - 100.0) ** 2 + (y - 100.0) ** 2))
    sampler = sampler_for(model, face=FACE)
    record = contact(sampler, pose_at(SKIN_Z))
    corner = c * (14.4**2 + 14.7**2)
    assert record["max_air_path_mm"] == pytest.approx(corner, abs=0.7)
    assert record["max_air_path_mm"] > 2 * 14.4**2 * c  # more than the lateral edge alone
    assert not record["within_tolerance"]
    assert 0.5 < record["fraction_in_air"] < 1.0  # the center touches
    assert record["image_plane_max_air_path_mm"] == pytest.approx(c * 14.4**2, abs=0.6)
    assert abs(record["face_to_skin_tilt_lateral_deg"]) < 1.0  # symmetric bowl: no net tilt
    assert abs(record["face_to_skin_tilt_elevation_deg"]) < 1.0
    # Pressing in 4 mm brings the whole rim into tissue (the face is pressed into the skin).
    assert contact(sampler, pose_at(SKIN_Z, inward=corner + 1.0))["within_tolerance"]


def test_outside_coverage_elements_reject_the_pose():
    sampler = sampler_for(SyntheticModel(), face=FACE)
    pose = pose_at(SKIN_Z)
    edge = replace(pose, origin_mm=np.array([12.0, 100.0, SKIN_Z]))  # footprint leaves the volume
    record = contact(sampler, edge)
    assert not record["within_tolerance"] and record["invalid_elements"] > 0


def test_default_selection_is_unchanged_and_the_measure_is_added():
    model = SyntheticModel()
    plain = sampler_for(model)
    measured = sampler_for(model, face=FACE)
    for view in ps.VIEWS:
        a, b = plain.nominal(view), measured.nominal(view)
        for name in ("origin_mm", "axis", "lateral", "target_mm", "contact_mm"):
            assert np.array_equal(getattr(a, name), getattr(b, name)), (view, name)
        old, new = plain.describe(view, a), measured.describe(view, b)
        assert "face_contact" not in old and new.pop("face_contact")["within_tolerance"] in (
            True,
            False,
        )
        assert old == new


def oblique_plane():
    """Skin plane normal to the synthetic apical beams, where a face can lie flat on the skin."""
    return ShapedSkin(lambda x, y: (60.0 - 0.66 * x) / 0.75)


def test_a_floating_pose_is_audited_not_rejected_and_the_bin_needs_a_footprint():
    sampler = sampler_for(oblique_plane(), face=FACE)
    seated = sampler.nominal("A4C")
    floating = replace(seated, origin_mm=seated.origin_mm - 3.0 * seated.axis)
    record = sampler.describe("A4C", floating)
    assert record["status"] == "clear_central_ray"  # no tolerance gate: the measure is recorded
    assert record["face_contact"]["within_tolerance"] is False and "probe" in record
    assert record["face_contact"]["max_air_path_mm"] > 3.0
    with pytest.raises(ValueError, match="needs a face footprint"):
        sampler_for(oblique_plane(), face_bin_mm=1.5)
    with pytest.raises(ValueError, match="positive bin"):
        sampler_for(oblique_plane(), face=FACE, face_bin_mm=0.0)


def test_bins_quantise_air_and_unknown_air_ranks_last():
    sampler = sampler_for(SyntheticModel(), face=FACE, face_bin_mm=1.5)
    assert [sampler.air_bin(x) for x in (0.0, 1.25, 1.5, 2.75, 3.0)] == [0, 0, 1, 1, 2]
    assert sampler.air_bin(None) > sampler.air_bin(1e3)


def test_a_window_already_in_the_lowest_bin_is_selected_as_before():
    model = oblique_plane()
    old = sampler_for(model, face=FACE).nominal("A4C")
    coarse = sampler_for(model, face=FACE, face_bin_mm=10.0)  # every audited window shares bin 0
    kept = coarse.nominal("A4C")
    for name in ("origin_mm", "axis", "lateral", "contact_mm"):
        assert np.array_equal(getattr(old, name), getattr(kept, name))
    record = coarse.contact_candidates["A4C"]
    assert record["selected_bin"] == 0 and record["selected_rank_in_existing_order"] == 0
    assert record["passed_over"] == []


def test_lower_bin_first_then_the_existing_order_inside_a_bin():
    model = oblique_plane()
    free = sampler_for(model, face=FACE)
    old = free.nominal("A4C")
    fine = sampler_for(model, face=FACE, face_bin_mm=0.5)
    chosen = fine.nominal("A4C")
    assert not np.array_equal(old.contact_mm, chosen.contact_mm)
    table = fine.contact_candidates["A4C"]
    assert table["selected_rank_in_existing_order"] == len(table["passed_over"]) >= 1
    assert all(w["bin"] > table["selected_bin"] for w in table["passed_over"])  # strictly worse
    scores = [w["score"] for w in table["passed_over"]]
    assert scores == sorted(scores)  # taken in the existing order
    assert table["selected_worst_air_mm"] < table["passed_over"][0]["worst_air_mm"]
    assert np.allclose(table["passed_over"][0]["contact_mm"], old.contact_mm)
    group = table["selected_views"]
    assert sorted(group) == sorted(ps.APICAL)  # the worst of the four views decides
    assert table["selected_worst_air_mm"] == max(v["max_air_path_mm"] for v in group.values())
    for view in ps.APICAL:  # the apical views keep sharing one window
        assert np.array_equal(fine.nominal(view).contact_mm, chosen.contact_mm)
    again = sampler_for(model, face=FACE, face_bin_mm=0.5).nominal("A4C")
    assert np.array_equal(again.origin_mm, chosen.origin_mm)  # deterministic


class Guarded(ps.PoseSampler):
    """A sampler whose apex check only accepts the contacts in ``keep`` (None: every window)."""

    keep = None

    def apex_in_sector(self, view, pose):
        if self.keep is None:
            return False
        return any(np.allclose(pose.contact_mm, c) for c in self.keep)


def test_apex_check_and_plane_conventions_are_the_audits_own():
    sampler = sampler_for(oblique_plane(), face=FACE)
    for view in ps.APICAL:
        pose = sampler.nominal(view)
        assert sampler.apex_in_sector(view, pose) == sampler.describe(view, pose)["apex_in_sector"]
    a4c = sampler.nominal("A4C")
    assert all(sampler.plane_checks(v, sampler.nominal(v), a4c) for v in ps.APICAL)
    a5c = sampler.nominal("A5C")
    assert not sampler.plane_checks("A5C", sampler.tilt(a5c, elevation_deg=3.0), a4c)  # >0.5 mm
    with pytest.raises(ValueError, match="No plane convention"):
        sampler.plane_checks("PLAX", a4c, a4c)


def test_protecting_the_view_leaves_the_old_pose_and_the_warning_names_it():
    from cardioforger.imaging.us import generate_view as gv

    model = oblique_plane()
    old = sampler_for(model, face=FACE).nominal("A4C")
    free = sampler_for(model, face=FACE, face_bin_mm=0.5)
    assert not np.array_equal(free.nominal("A4C").contact_mm, old.contact_mm)  # air has room
    guarded = Guarded(
        model, model.arrays(), depth_mm=150.0, nominal_inward_mm=0.0, face=FACE, face_bin_mm=0.5
    )
    guarded.keep = [old.contact_mm]  # every other window loses its apex
    kept = guarded.nominal("A4C")
    for name in ("origin_mm", "axis", "lateral", "contact_mm"):
        assert np.array_equal(getattr(kept, name), getattr(old, name))
    table = guarded.contact_candidates["A4C"]
    assert table["old_choice_kept"] and table["old_choice"]["shows_the_view"]
    stages = table["stages"]
    assert stages["show_the_view"] == 1 and stages["lower_air_bin_than_old"] == 0
    assert stages["no_more_obstructed"] > stages["apex_in_sector"] == 1
    records = guarded.sample(["A4C"], [], per_cell=1)
    (warning,) = gv.face_air_warnings(records, {"pose_selection": {"face_air_bin_mm": 0.5}})
    assert warning["old_choice_kept"] and "original choice was kept" in warning["message"]


def test_the_old_choice_stays_a_candidate_even_when_it_fails_the_view_checks():
    model = oblique_plane()
    old = sampler_for(model, face=FACE).nominal("A4C")
    none = Guarded(
        model, model.arrays(), depth_mm=150.0, nominal_inward_mm=0.0, face=FACE, face_bin_mm=0.5
    )  # keep=None: no window shows the view, the old one included
    kept = none.nominal("A4C")
    assert np.array_equal(kept.contact_mm, old.contact_mm)
    table = none.contact_candidates["A4C"]
    assert table["old_choice_kept"] and not table["old_choice"]["shows_the_view"]
    assert table["stages"]["show_the_view"] == 0 and table["stages"]["audited_for_air"] == 1


def test_plax_has_no_apex_requirement():
    model = SyntheticModel()
    guarded = Guarded(
        model, model.arrays(), depth_mm=150.0, nominal_inward_mm=0.0, face=FACE, face_bin_mm=0.5
    )  # the apex check fails everywhere: it must not touch PLAX
    guarded.nominal("PLAX")
    table = guarded.contact_candidates["PLAX"]
    assert table["stages"]["show_the_view"] == table["stages"]["no_more_obstructed"] >= 1
    assert table["selected_view_checks"]["PLAX"] == {"apex_in_sector": None, "plane": None}


def test_a_window_with_air_is_still_selected_and_named_in_a_warning():
    from cardioforger.imaging.us import generate_view as gv

    sampler = sampler_for(SyntheticModel(), face=FACE, face_bin_mm=1.5)
    records = sampler.sample(["PLAX"], [], per_cell=1)  # every flat-skin window floats at an edge
    table = records[0]["contact_window_selection"]
    assert table["selected_bin"] >= 1 and table["stages"]["audited_for_air"] >= 1
    config = {"pose_selection": {"face_air_bin_mm": 1.5}}
    (warning,) = gv.face_air_warnings(records, config)
    assert warning["name"] == "air_under_probe_face" and warning["poses"] == ["PLAX-nominal"]
    assert warning["max_air_path_mm"] == table["selected_worst_air_mm"]
    assert f"{warning['max_air_path_mm']:.2f} mm" in warning["message"]
    assert gv.face_air_warnings(records, {}) == []  # earlier versions never warn


# Nominal poses of the v1 default model (prepared-volume mm) per preset version: v9 holds the
# poses the sampler wrote before any contact audit existed; v12 prefers the least air under the
# probe face.
V1_POSES = json.loads((Path(__file__).parent / "us_v1_default_poses.json").read_text())
V1_VERSIONS = {
    "us-view-default-v9-harmonic-pools": None,
    "us-view-default-v12-face-air-preference": V1_POSES["bin_mm"],
}


@pytest.fixture(scope="module")
def v1_model():
    from cardioforger.anatomy.model import AnatomicalModel
    from cardioforger.core.artifacts import artifact_root

    path = artifact_root() / V1_POSES["model"]
    if not path.is_file():
        pytest.skip("v1 default anatomical model is not in the artifact root")
    model = AnatomicalModel.load(path)
    try:
        return model, ps.load_source_frame(model, ps.find_source_frame(model))
    except (FileNotFoundError, ValueError) as error:
        pytest.skip(f"pinned source frame unavailable: {error}")
