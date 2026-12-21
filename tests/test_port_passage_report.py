"""Report-only port geometry: passage probe, cap measures and flags (synthetic geometry)."""

import numpy as np
import pytest

from cardioforger.flow import port_passage_report as report

H = 1.5e-3


def _tube_with_neck(neck_cells, radius_cells=8, length=60, neck_at=24):
    """A fluid mask: a tube along z with a neck of ``neck_cells`` across at ``neck_at`` cells."""
    size = 41
    grid = np.arange(size) - size // 2
    x, y = np.meshgrid(grid, grid, indexing="ij")
    radial = np.hypot(x, y)
    mask = np.zeros((size, size, length), bool)
    for k in range(length):
        r = neck_cells / 2 if abs(k - neck_at) <= 1 else radius_cells
        mask[:, :, k] = radial <= r
    return mask


def test_passage_profile_finds_the_neck_and_its_width_in_cells():
    mask = _tube_with_neck(neck_cells=2)
    origin = np.array([-(41 // 2) * H, -(41 // 2) * H, 0.0])
    rows = report.passage_profile(mask, origin, H, np.zeros(3), np.array([0.0, 0, 1]))
    narrowest = min(rows, key=lambda row: row["area_m2"])
    assert narrowest["depth_m"] == pytest.approx(24 * H, abs=3e-3)  # at the neck, 2 mm sampling
    assert narrowest["width_cells"] < 3.0
    wide = max(rows, key=lambda row: row["area_m2"])
    assert wide["width_cells"] == pytest.approx(16, abs=1.5)  # the tube: 2 x 8 cells
    # a straight tube has no neck
    straight = report.passage_profile(
        _tube_with_neck(neck_cells=16), origin, H, np.zeros(3), np.array([0.0, 0, 1])
    )
    assert min(row["width_cells"] for row in straight) > 14


def test_passage_follows_a_bend_and_stops_where_it_opens_into_the_chamber():
    size, length = 61, 70
    grid = np.arange(size) - size // 2
    x, y = np.meshgrid(grid, grid, indexing="ij")
    mask = np.zeros((size, size, length), bool)
    for k in range(length):
        shift = 0 if k < 20 else min(k - 20, 12)  # the tube drifts sideways by 12 cells
        radius = 5 if k < 50 else 18  # and opens into a wide chamber at cell 50
        mask[:, :, k] = np.hypot(x - shift, y) <= radius
    origin = np.array([-(size // 2) * H, -(size // 2) * H, 0.0])
    rows = report.passage_profile(
        mask,
        origin,
        H,
        np.zeros(3),
        np.array([0.0, 0, 1]),
        opens_at_area_m2=3 * np.pi * (5 * H) ** 2,
    )
    assert min(row["width_cells"] for row in rows) > 8  # the bend does not close the passage
    assert rows[-1]["depth_m"] < 56 * H  # stopped soon after the opening at 50 cells
    # a lumen that really ends is reported as zero area, not skipped
    mask[:, :, 30:] = False
    dead = report.passage_profile(mask, origin, H, np.zeros(3), np.array([0.0, 0, 1]))
    assert dead[-1]["area_m2"] == 0.0


def test_needed_speed_is_flow_over_the_narrowest_area_and_flags_follow_the_thresholds():
    rows = [
        {"depth_m": 0.01, "area_m2": 2e-4, "width_cells": 9.0},
        {"depth_m": 0.03, "area_m2": 4e-6, "width_cells": 1.0},
    ]
    passage = report.passage_minimum(rows, -9.8e-5)
    assert passage["depth_m"] == 0.03
    assert passage["needed_mean_speed_m_s"] == pytest.approx(9.8e-5 / 4e-6)
    assert report.passage_flags(passage, 2.0) == ["passage"]
    assert report.passage_flags({"width_cells": 6.0}, 4.5) == ["peak_speed"]
    assert report.passage_flags({"width_cells": 6.0}, 3.9) == []
    closed = report.passage_minimum([{"depth_m": 0.0, "area_m2": 0.0, "width_cells": 0.0}], 1e-5)
    assert closed["needed_mean_speed_m_s"] is None


def test_cap_measures_report_area_aspect_and_planarity_of_the_rim():
    angle = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    rim = np.arange(40)
    nodes = np.c_[10e-3 * np.cos(angle), 5e-3 * np.sin(angle), 1e-3 * np.cos(2 * angle)]
    cap = np.array([(0, i, i + 1) for i in range(1, 39)])
    measures = report.cap_measures(nodes, cap, rim)
    assert measures["rim_aspect_ratio"] == pytest.approx(2.0, rel=0.05)
    assert measures["rim_planarity_max_m"] == pytest.approx(1e-3, rel=0.05)
    assert 0.6e-3 < measures["rim_planarity_rms_m"] < 0.8e-3
    assert measures["area_m2"] == pytest.approx(np.pi * 10e-3 * 5e-3, rel=0.1)
    flat = np.c_[nodes[:, :2], np.zeros(40)]
    assert report.cap_measures(flat, cap, rim)["rim_planarity_max_m"] < 1e-12
