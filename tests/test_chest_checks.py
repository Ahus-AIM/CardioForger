"""The per-view and per-chest checks of a heart in a prepared chest."""

import numpy as np
import pytest

from cardioforger.components.chest_fit import chest_checks as checks

BOX = [[0.0, 0.0, 100.0], [100.0, 100.0, 200.0]]


def plane(z0, z1, n=40):
    x, y, z = np.meshgrid(
        np.linspace(10, 90, n), np.linspace(10, 90, n), np.linspace(z0, z1, n), indexing="ij"
    )
    return np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)


def test_a_plane_inside_the_ct_crop_is_inside():
    result = checks.view_outside_ct(plane(120, 180), BOX)
    assert result["verdict"] == "inside_ct" and result["fraction_outside_ct_crop"] == 0.0


def test_a_plane_that_leaves_through_the_caudal_face_is_outside_ct_by_its_fraction():
    result = checks.view_outside_ct(
        plane(70, 130), BOX
    )  # half of the z range lies below the box at 100
    assert result["fraction_outside_ct_crop"] == pytest.approx(0.5, abs=0.03)
    assert result["verdict"] == "outside_ct"


def test_the_measured_chests_fall_on_the_two_sides_of_the_limit():
    for fraction, verdict in (
        (0.0073, "inside_ct"),
        (0.1381, "outside_ct"),
    ):  # s0011 and s0076, A2C
        n = 10000
        points = np.tile([50.0, 50.0, 150.0], (n, 1))
        points[: round(fraction * n), 2] = 50.0
        assert checks.view_outside_ct(points, BOX)["verdict"] == verdict


def test_a_heart_that_fills_its_footprint_and_one_that_leaves_a_leftover():
    footprint = np.zeros((20, 20, 20), bool)
    footprint[4:16, 4:16, 4:16] = True
    full = footprint.copy()
    small = np.zeros_like(footprint)
    small[6:14, 6:14, 6:14] = True
    ok = checks.heart_fills_its_footprint(footprint, full, 0.001)
    assert ok["verdict"] == "heart_fills_its_footprint" and ok["leftover_ml"] == 0.0
    low = checks.heart_fills_its_footprint(footprint, small, 0.001)
    assert (
        low["leftover_fraction"] == pytest.approx(1 - 512 / 1728)
        and low["verdict"] == "footprint_leftover"
    )
    assert 0.25 < checks.FOOTPRINT_LEFTOVER_LIMIT < 0.465  # s0011 and s0076


def _field(shape=(8, 8, 8), body=None):
    from types import SimpleNamespace

    from cardioforger.anatomy.chest_field import UNKNOWN

    class_index = np.zeros(
        (*shape, 2), np.uint8
    )  # index 0 -> code 0 (air), index 1 -> code 5 (tissue)
    weight = np.full((*shape, 2), 255, np.uint8)
    for lo, hi in body or []:
        class_index[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2], 0] = 1
    return SimpleNamespace(
        codes=np.array([0, 5], np.uint16), class_index=class_index, weight=weight,
        origin_mm=np.zeros(3), spacing_mm=1.0, shape=shape, unknown=UNKNOWN,
    )  # fmt: skip


def test_the_body_reaches_a_face_where_tissue_lies_in_its_layer_and_air_elsewhere_is_not_body(
    monkeypatch,
):
    monkeypatch.setattr(checks, "BODY_REACH_MIN_CM2", 0.1)
    field = _field(body=[((2, 2, 0), (6, 6, 8))])  # a column of tissue through z
    body = checks.body_at_ct_faces(field, [[0.0, 0.0, 0.0], [8.0, 8.0, 8.0]])
    assert body["z-"]["reaches"] and body["z+"]["reaches"] and body["z-"]["body_area_cm2"] == 0.2
    assert not body["x-"]["reaches"] and not body["y+"]["reaches"]
    assert body["z-"]["face_area_cm2"] == 0.6


def test_the_view_record_splits_the_field_and_the_strips_by_face_and_keeps_body_reached_faces():
    box = [[0.0, 0.0, 100.0], [100.0, 100.0, 200.0]]
    field = np.stack([plane(70, 130)[:, 0], plane(70, 130)[:, 1], plane(70, 130)[:, 2]], 1)
    strip = np.array([[50.0, 120.0, 150.0], [50.0, 50.0, 150.0]])  # half beyond y+
    body = {f: {"reaches": f in ("z-", "z+")} for f in checks.FACES}
    record = checks.beyond_ct_faces(field, [strip], box, body)
    assert record["fov"]["per_face"]["z-"] == pytest.approx(0.5, abs=0.03)
    assert record["strips"][0]["per_face"]["y+"] == 0.5 and record["strips"][0]["union"] == 0.5
    assert set(record["beyond_body_reached_faces"]["fov"]) == {"z-"}  # y+ has no body
    assert record["beyond_body_reached_faces"]["strips"] == [{}]  # the strip leaves through y+ only
    assert record["outside_ct"] == "outside_ct"
