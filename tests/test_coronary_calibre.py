"""The calibre adaptation, the last rule of the lift's fallback chain: bounds, record, glue."""

from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.anatomy import coronary_calibre as K
from cardioforger.anatomy import coronary_v2 as C
from cardioforger.anatomy import pericardium_v2_prepare as P
from cardioforger.anatomy.vascular import Junction, Segment, VascularNetwork

WALL = 0.0003


def _network(radius=0.0013, stem=False, length=0.06):
    x = np.linspace(0.0, length, int(length / 0.00025) + 1)
    points = np.c_[x, np.zeros_like(x), np.zeros_like(x)]
    up, down = ("left_ostium", "j") if stem else ("a", "b")
    nodes = {up: Junction(up, points[0], "n"), down: Junction(down, points[-1], "n")}
    edge = Segment(
        "left_main" if stem else "s", "v", "l", "coronary_artery", up, down, points,
        np.full(len(points), radius), WALL, "test",
    )  # fmt: skip
    return VascularNetwork(nodes, {edge.id: edge}, {}).validate()


def _height(clearance_at, bump_mm, radius_mm=1.3):
    """Signed distance (mm) to a plane at ``radius + wall`` below the tube axis, with a dip of
    ``bump_mm`` at ``clearance_at`` (metres along x): the tube is that much too wide there."""

    def height(points):
        x = np.asarray(points)[:, 0]
        h = np.full(len(x), radius_mm + 0.3) - bump_mm * np.exp(
            -0.5 * ((x - clearance_at) / 0.003) ** 2
        )
        return h, np.tile([0.0, 0.0, 1.0], (len(x), 1))

    return height


def _audit(network, height):
    edge = next(iter(network.segments.values()))
    points = np.asarray(edge.points_m)
    clearance = np.asarray(height(points)[0]) * 1e-3 - np.asarray(edge.radius_m) - edge.wall_m
    k = int(clearance.argmin())
    return {
        "status": "verified_limited" if clearance.min() >= -1e-6 else "rejected",
        "inside_chamber_samples": {"LV": 0, "RV": 0, "LA": 0, "RA": 0},
        "inside_native_myocardium_samples": 0,
        "nonjunction_near_centreline_crossings": [],
        "minimum_signed_epicardial_face_gap_m": 0.0,
        "wall_clearance_minima": {
            edge.id: {"clearance_m": float(clearance[k]), "point_m": points[k].tolist()}
        },
    }


def test_a_wall_only_deficit_inside_the_bounds_is_narrowed_with_a_taper_and_recorded():
    network = _network()
    height = _height(0.03, 0.05)  # 0.05 mm short at the middle, radius 1.3 mm: 3.8 %
    verdict = _audit(network, height)
    assert K.wall_only(verdict)
    adapted, result, record = K.adapt(network, height, verdict, lambda n: _audit(n, height), 0.9)
    assert adapted is not None and result["status"] == "verified_limited"
    radius = np.asarray(adapted.segments["s"].radius_m)
    narrowing = 0.0013 - radius
    assert narrowing.max() == pytest.approx(0.05e-3 + K.RESERVE_M, rel=0.2)
    assert narrowing.max() <= min(0.1 * 0.0013, 0.15e-3)
    x = np.asarray(adapted.segments["s"].points_m)[:, 0]
    nominal = (
        np.asarray(height(np.asarray(network.segments["s"].points_m))[0]) * 1e-3 - 0.0013 - WALL
    )
    short = x[nominal < 0.0]
    far = np.abs(x[:, None] - short[None, :]).min(1) >= K.TAPER_M
    assert far.any() and (narrowing[far] == 0.0).all()  # back to the nominal calibre 5 mm away
    assert (narrowing[~far] > 0).any()
    row = record["segments"][0]
    assert record["adapted"] and row["segment"] == "s"
    assert row["nominal_radius_mm"] == pytest.approx(1.3) and row["delivered_radius_mm"] < 1.3
    assert row["bound_mm"] == pytest.approx(0.13) and record["deficit_before_mm"] > 0.049


def test_a_deficit_beyond_the_bound_is_not_adapted_and_the_verdict_stays():
    network = _network()
    height = _height(0.03, 0.2)  # 0.2 mm: beyond 0.13 mm (10 % of 1.3 mm)
    verdict = _audit(network, height)
    adapted, result, record = K.adapt(network, height, verdict, lambda n: _audit(n, height), 0.9)
    assert adapted is None and result is verdict and "beyond the bound" in record["reason"]
    network = _network(radius=0.0030)
    height = _height(0.03, 0.2, radius_mm=3.0)
    adapted, _, record = K.adapt(
        network, height, _audit(network, height), lambda n: _audit(n, height), 0.9
    )
    assert adapted is None and "beyond the bound" in record["reason"]  # 0.15 mm caps a 3 mm vessel


def test_a_deficit_with_a_crossing_or_tissue_is_not_wall_only():
    network = _network()
    verdict = _audit(network, _height(0.03, 0.05))
    assert K.wall_only(verdict)
    crossing = {**verdict, "nonjunction_near_centreline_crossings": [{"segments": ["a", "b"]}]}
    tissue = {**verdict, "inside_native_myocardium_samples": 1}
    chamber = {**verdict, "inside_chamber_samples": {"LV": 1, "RV": 0, "LA": 0, "RA": 0}}
    assert not any(K.wall_only(v) for v in (crossing, tissue, chamber))
    assert not K.wall_only({**verdict, "status": "verified_limited"})


def test_the_first_three_millimetres_of_an_ostial_end_and_a_stem_floor_are_never_touched():
    network = _network(stem=True)
    height = _height(0.001, 0.05)  # the deficit lies 1 mm from the ostium
    adapted, _, record = K.adapt(
        network, height, _audit(network, height), lambda n: _audit(n, height), 0.9
    )
    assert adapted is None and "first 3 mm" in record["reason"]
    network = _network(radius=0.0010, stem=True)  # 1.0 mm: 0.09 mm narrower is 0.91 mm < 0.952 mm
    height = _height(0.03, 0.07, radius_mm=1.0)
    adapted, _, record = K.adapt(
        network, height, _audit(network, height), lambda n: _audit(n, height), 0.9
    )
    floor = K.STEM_FLOOR_MM * 0.9
    assert adapted is None and "calibre floor" in record["reason"]
    assert floor > 1.0 - 0.09


def _glue(monkeypatch, verdicts):
    """lift_and_screen with the screen verdicts ``verdicts`` (the first lift, then each rule)."""
    calls = iter(verdicts)

    def lift_network(network, height, context, recipe, passes=3, **rule):
        return SimpleNamespace(segments={"a": SimpleNamespace(points_m=np.zeros((2, 3)))}), {}

    monkeypatch.setattr(C, "lift_network", lift_network)
    monkeypatch.setattr(C, "repair_network", lambda network, height: (network, {"passes": 0}))
    monkeypatch.setattr(C, "split_takeoffs", lambda network: (network, []))
    monkeypatch.setattr(C, "check_takeoffs", lambda *a: {})
    monkeypatch.setattr(C, "SurfaceHeight", lambda surface: surface)
    monkeypatch.setattr(P, "repair_local_routes", lambda lifted, t, v, *r, **k: (lifted, [], v))
    adapt_calls = []
    monkeypatch.setattr(
        K, "adapt", lambda *a: adapt_calls.append(a[2]) or (None, a[2], {"adapted": False})
    )
    template = SimpleNamespace(network=SimpleNamespace())
    return adapt_calls, lambda: P.lift_and_screen(
        template, None, None, None, None, None, lambda n: next(calls)
    )


def _verdict(deficit_mm, crossing=False):
    return {
        "status": "rejected",
        "inside_chamber_samples": {"LV": 0, "RV": 0, "LA": 0, "RA": 0},
        "inside_native_myocardium_samples": 0,
        "nonjunction_near_centreline_crossings": [
            {"segments": ["a", "b"], "min_centreline_distance_m": 2e-4}
        ]
        if crossing
        else [],
        "minimum_signed_epicardial_face_gap_m": 0.0,
        "wall_clearance_minima": {"a": {"clearance_m": -deficit_mm * 1e-3, "point_m": [0, 0, 0]}},
    }


def test_the_calibre_rule_follows_the_position_rules_and_takes_the_best_wall_only_attempt(
    monkeypatch,
):
    deficits = [0.3, 0.2, 0.08, 0.1, 0.12, 0.09]  # the first lift, then the five rules
    calls, run = _glue(monkeypatch, [_verdict(d) for d in deficits])
    run()
    assert len(calls) == 1 and calls[0]["wall_clearance_minima"]["a"][
        "clearance_m"
    ] == pytest.approx(-0.08e-3)


def test_an_attempt_with_a_crossing_is_not_offered_to_the_calibre_rule(monkeypatch):
    verdicts = [_verdict(0.05, crossing=True)] * 6
    calls, run = _glue(monkeypatch, verdicts)
    run()
    assert calls == []
