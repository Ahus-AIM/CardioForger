"""Named-view probe poses with graded handling variation on a fixed label volume."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.anatomy.model import AnatomicalModel
from cardioforger.imaging.parts import CHAMBER_SURFACES
from cardioforger.imaging.us import pose_sampler as ps

SHAPE = (240, 200, 170)
SKIN_Z = 20.0


class SyntheticModel(AnatomicalModel):
    """A hand-built label box: skin at z=20, a rib bar, a lung slab and a native heart.

    Native metres map to volume millimetres by scale only, so probe records can be
    checked against the volume geometry directly.
    """

    def __init__(self, source_sha="0" * 64):
        volume = np.zeros(SHAPE, np.uint16)
        volume[:, :, int(SKIN_Z) :] = 103  # soft tissue body
        x, y, z = np.ogrid[: SHAPE[0], : SHAPE[1], : SHAPE[2]]
        heart = (x - 110) ** 2 + (y - 100) ** 2 + (z - 72) ** 2 < 34**2
        volume[heart] = 1030
        volume[heart & ((x - 105) ** 2 + (y - 100) ** 2 + (z - 72) ** 2 < 14**2)] = 2131
        volume[:, 78:85, int(SKIN_Z) : int(SKIN_Z) + 10] = 5  # rib bar along x
        volume[:, 135:, int(SKIN_Z) : 70] = 63  # lung slab beside the apical window
        self.array = volume
        classes = {
            "0": {"name": "air", "category": "air"},
            "5": {"name": "Rib", "category": "bone"},
            "63": {"name": "Lung", "category": "lung"},
            "103": {"name": "Soft tissue (body)", "category": "soft"},
            "1030": {"name": "myocardium", "category": "cardiac_muscle"},
            "2131": {"name": "LV blood", "category": "blood"},
        }
        document = {
            "classes": classes,
            "grid": {"shape": list(SHAPE), "spacing_mm": 1.0, "origin_mm": [0, 0, 0]},
            "source_frame": {"source_frame_sha256": source_sha, "time_s": 0.2},
            "time_s": 0.2,
        }
        points = np.array(
            [
                [90, 100, 50],
                [130, 100, 90],
                [140, 125, 90],
                [105, 125, 70],
                [105, 100, 70],
                [105, 125, 70],
            ],
            float,
        )
        triangles = np.array([[0, 1, 4], [3, 5, 2], [1, 2, 3], [0, 3, 5]])
        case = {
            "triangles": triangles,
            "surface_ids": np.array([CHAMBER_SURFACES[k] for k in ("LV", "RV", "LA", "RA")]),
            "cells": np.array([[0, 1, 2, 3]]),
            "parameters": np.array([[0] * 10 + [35, 0]]),
        }
        super().__init__(Path("synthetic/model.json"), document, SimpleNamespace(case=case), "syn")
        self.native_points = points / 1000.0

    def arrays(self):
        p = self.native_points
        return {
            "position": p,
            "valve_mitral_position_m": p[[1]],
            "valve_tricuspid_position_m": p[[2]],
            "valve_aortic_position_m": np.array([[138, 100, 82]]) / 1000.0,
        }

    def query_volume(self, points_mm, position):
        index = np.rint(np.asarray(points_mm)).astype(int)
        inside = ((index >= 0) & (index < np.array(SHAPE))).all(-1)
        out = np.full(len(index), 65535, np.uint16)
        out[inside] = self.array[tuple(index[inside].T)]
        return out

    def native_to_volume(self, points_m, position):
        return np.asarray(points_m) * 1000.0

    def volume_to_native(self, points_mm, position):
        return np.asarray(points_mm) / 1000.0


@pytest.fixture(scope="module")
def sampler():
    model = SyntheticModel()
    return ps.PoseSampler(model, model.arrays(), depth_mm=150.0, nominal_inward_mm=0.0)


def test_nominal_views_sit_on_skin_with_clear_rays_and_view_conventions(sampler):
    marks = sampler.marks
    for view in ps.VIEWS:
        pose = sampler.nominal(view)
        record = sampler.describe(view, pose)
        assert record["status"] == "clear_central_ray", view
        assert record["central_ray_at_contact"]["passed"]
        assert pose.contact_mm[2] == pytest.approx(SKIN_Z, abs=0.6)
        assert np.allclose(pose.origin_mm, pose.contact_mm)
        assert abs(pose.axis @ pose.lateral) < 1e-9
        assert pose.axis[2] > 0  # beams enter through the z=20 skin
        probe = record["probe"]
        np.testing.assert_allclose(probe["origin_m"], pose.origin_mm / 1000.0)
        np.testing.assert_allclose(probe["axis"], pose.axis, atol=1e-9)
    a4c = sampler.nominal("A4C")
    assert a4c.lateral @ (marks.lv - marks.rv) > 0  # LV to the viewer's right
    a2c = sampler.nominal("A2C")
    assert abs(a2c.lateral @ a4c.lateral) < 0.2  # orthogonal apical planes
    assert a2c.lateral @ (marks.aortic - marks.mitral) > 0  # anterior wall on the right
    a3c = sampler.nominal("A3C")
    assert abs((marks.aortic - a3c.origin_mm) @ a3c.elevation) < 3.0  # aortic root in plane
    a5c = sampler.nominal("A5C")
    assert abs((marks.aortic - a5c.origin_mm) @ a5c.elevation) < 0.5  # tilted into plane
    assert (
        sampler.describe("A5C", a5c)["apex_offplane_mm"]
        > sampler.describe("A4C", a4c)["apex_offplane_mm"]
    )
    plax = sampler.nominal("PLAX")
    assert plax.lateral @ (marks.mitral - marks.apex) > 0  # apex to the viewer's left
    assert abs(plax.axis @ marks.long) < 0.5  # beam roughly across the long axis


def test_shift_bands_are_nested_and_single_axis(sampler):
    rng = np.random.default_rng(3)
    for level, lower in zip(ps.LEVEL_ORDER, (None, "low", "medium"), strict=True):
        hi = ps.LEVELS[level]
        lo = ps.LEVELS[lower] if lower else ps.Level("none", 0, 0, 0)
        for kind in ps.SHIFTS:
            shift = sampler.draw_shift(kind, level, rng)
            values = {
                "lateral": (shift.lateral_mm, lo.translate_mm, hi.translate_mm),
                "intercostal": (shift.intercostal_mm, lo.translate_mm, hi.translate_mm),
                "inward": (shift.inward_mm, lo.inward_mm, hi.inward_mm),
                "tilt_lateral": (shift.tilt_lateral_deg, lo.tilt_deg, hi.tilt_deg),
                "tilt_elevation": (shift.tilt_elevation_deg, lo.tilt_deg, hi.tilt_deg),
            }
            if kind == "joint":
                assert abs(shift.lateral_mm) <= hi.translate_mm
                assert 0 <= shift.inward_mm <= hi.inward_mm
                assert abs(shift.tilt_elevation_deg) <= hi.tilt_deg
                continue
            for name, (value, low, high) in values.items():
                if name == kind:
                    assert low <= abs(value) <= high
                else:
                    assert value == 0.0
    with pytest.raises(ValueError):
        sampler.draw_shift("roll", "low", rng)


def test_slides_follow_skin_and_reaim_while_tilts_and_pressing_keep_contact(sampler):
    nominal = sampler.nominal("A4C")
    slid = sampler.shifted("A4C", nominal, ps.Shift("lateral", "high", lateral_mm=15.0))
    moved = slid.contact_mm - nominal.contact_mm
    assert moved @ nominal.lateral == pytest.approx(15.0, abs=0.6)
    assert slid.contact_mm[2] == pytest.approx(SKIN_Z, abs=0.6)
    assert np.allclose(slid.target_mm, nominal.target_mm)
    assert np.allclose(ps.unit(slid.target_mm - slid.origin_mm), slid.axis)
    cranial = sampler.shifted("A4C", nominal, ps.Shift("intercostal", "high", intercostal_mm=20.0))
    assert (cranial.contact_mm - nominal.contact_mm) @ sampler.marks.cranial > 0
    assert sampler.describe("A4C", cranial)["apex_offplane_mm"] != pytest.approx(
        sampler.describe("A4C", nominal)["apex_offplane_mm"]
    )
    pressed = sampler.shifted("A4C", nominal, ps.Shift("inward", "medium", inward_mm=6.0))
    assert np.allclose(pressed.contact_mm, nominal.contact_mm)
    assert np.allclose(pressed.origin_mm, nominal.contact_mm + 6.0 * nominal.axis)
    record = sampler.describe("A4C", pressed)
    assert record["inward_mm"] == pytest.approx(6.0)
    assert record["central_ray_at_contact"]["passed"]  # audited at the skin contact
    tilted = sampler.shifted(
        "A4C", nominal, ps.Shift("tilt_elevation", "high", tilt_elevation_deg=12.0)
    )
    assert np.allclose(tilted.contact_mm, nominal.contact_mm)
    assert np.degrees(np.arccos(np.clip(tilted.axis @ nominal.axis, -1, 1))) == pytest.approx(
        12.0, abs=1e-6
    )
    assert abs(tilted.axis @ tilted.lateral) < 1e-9
    assert np.allclose(tilted.lateral, nominal.lateral, atol=1e-9)
    swept = sampler.shifted("A4C", nominal, ps.Shift("tilt_lateral", "high", tilt_lateral_deg=9.0))
    assert np.allclose(swept.elevation, nominal.elevation, atol=1e-9)


def test_rib_and_lung_on_the_path_are_reported_not_hidden(sampler):
    nominal = sampler.nominal("A4C")
    toward_rib = -np.sign(nominal.lateral[1]) * 20.0  # rib bar lies at y 78-84
    blocked = sampler.shifted("A4C", nominal, ps.Shift("lateral", "high", lateral_mm=toward_rib))
    record = sampler.describe("A4C", blocked)
    assert record["status"] == "obstructed_central_ray"
    assert record["central_ray_at_contact"]["bone_path_m"] > 0
    assert record["fan"]["bone_fraction"] > 0
    toward_lung = sampler.shifted(
        "A4C", nominal, ps.Shift("joint", "high", lateral_mm=0.0, intercostal_mm=0.0)
    )
    assert sampler.describe("A4C", toward_lung)["status"] == "clear_central_ray"
    lung_pose = ps.Pose(
        np.array([70.0, 145.0, SKIN_Z]),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 0.0]),
        nominal.target_mm,
        np.array([70.0, 145.0, SKIN_Z]),
    )
    assert sampler.fan(lung_pose, "A4C")["lung_fraction"] > 0.5


def test_sample_manifest_and_render_plan(tmp_path):
    frame = tmp_path / "frame.npz"
    model = SyntheticModel()
    np.savez(frame, **model.arrays())
    model.document["source_frame"]["source_frame_sha256"] = hashlib.sha256(
        frame.read_bytes()
    ).hexdigest()
    protocol = tmp_path / "protocol.json"
    protocol.write_text(
        json.dumps({"schema": 1, "frames": 24, "display": {"exposure_reference": 0.2}})
    )
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "schema": 1,
                "name": "ref",
                "source": {"anatomy": str(model.path)},
                "jobs": [{"id": "us-A4C", "modality": "us", "protocol": str(protocol), "seed": 7}],
                "output": {"directory": "x"},
            }
        )
    )
    manifest = ps.sample_to_manifest(
        model,
        frame,
        tmp_path / "samples",
        views=("A4C",),
        levels=("low", "high"),
        per_cell=1,
        seed=5,
        reference_request=request,
        reference_protocol=protocol,
    )
    assert len(manifest["poses"]) == 1 + 2 * len(ps.SHIFTS)
    assert sum(manifest["counts"].values()) == len(manifest["poses"])
    plan = json.loads((tmp_path / "samples" / "render" / "render-plan.json").read_text())
    assert (
        len(plan)
        == manifest["counts"]["clear_central_ray"] + manifest["counts"]["obstructed_central_ray"]
    )
    written = json.loads(Path(plan[0]["request"]).read_text())
    job = written["jobs"][0]
    assert job["id"] == "us-" + plan[0]["id"] and job["seed"] == 7
    doc = json.loads(Path(job["protocol"]).read_text())
    assert doc["frames"] == 1 and doc["start_time_s"] == 0.2
    assert doc["depth_m"] == 0.21  # apical default depth
    assert doc["display"]["exposure_reference"] == 0.2
    assert doc["probe"] == manifest["poses"][0]["probe"]
    with pytest.raises(ValueError, match="pinned geometry"):
        ps.load_source_frame(SyntheticModel(), frame)


def test_default_apical_probe_moves_ten_mm_inward_without_moving_anatomy():
    model = SyntheticModel()
    original = ps.PoseSampler(model, model.arrays(), depth_mm=150.0, nominal_inward_mm=0)
    updated = ps.PoseSampler(model, model.arrays(), depth_mm=150.0)
    for view in ps.APICAL:
        before, after = original.nominal(view), updated.nominal(view)
        np.testing.assert_allclose(before.contact_mm, after.contact_mm)
        assert np.linalg.norm(after.origin_mm - before.origin_mm) == pytest.approx(10.0)
        assert updated.describe(view, after)["inward_mm"] == pytest.approx(10.0)


def _moved_frame(model, shift_mm):
    frame = model.arrays()
    delta = np.asarray(shift_mm, float) / 1000.0
    return {k: v + delta for k, v in frame.items()}


def test_the_apex_gate_reads_every_frame_given_and_is_unknown_without_them():
    model = SyntheticModel()
    alone = ps.PoseSampler(model, model.arrays(), depth_mm=150.0, nominal_inward_mm=0.0)
    pose = alone.nominal("A4C")
    record = alone.describe("A4C", pose)
    assert record["apex_in_sector"] is True
    assert record["apex_in_sector_every_frame"]["verdict"] == "unknown"

    still = _moved_frame(model, [0, 0, 0])
    far = _moved_frame(model, [0, 90, 0])  # the heart leaves the sector in one frame
    beat = ps.PoseSampler(
        model, model.arrays(), depth_mm=150.0, nominal_inward_mm=0.0, frame_arrays=[still, far]
    )
    row = beat.describe("A4C", pose)
    assert row["apex_in_sector"] is True  # the source frame alone still passes
    assert row["apex_in_sector_every_frame"] == {
        "verdict": "failed",
        "frames": 2,
        "frames_outside": [1],
    }
    steady = ps.PoseSampler(
        model, model.arrays(), depth_mm=150.0, nominal_inward_mm=0.0, frame_arrays=[still, still]
    )
    assert steady.describe("A4C", pose)["apex_in_sector_every_frame"]["verdict"] == "passed"
