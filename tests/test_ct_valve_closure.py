"""The closure test of the semilunar shells (gate ``valve_shell_closure``)."""

import json

import numpy as np
import pytest

from cardioforger.components.ct_mesh import valve_closure, valves

R_MM, HEIGHT_MM, THICKNESS_M = 15.0, 8.0, 0.45e-3


def _shell(middle_radius_mm=(0.0, 0.0, 0.0)):
    """Three cusps on a ring of 15 mm radius: each is the fan from the middle point of its free
    edge (8 mm above the ring plane, at the given radius from the axis; the free edge runs from
    one commissure post through it to the next) to its attachment arc (z = 0, fixed, the posts
    8 mm high). Radius 0 coapts the three cusps at the center, more leaves a cusp short of it."""
    vertices, fixed, triangles, edges = [], [], [], []
    n = 8
    for cusp in range(3):
        centre = np.radians(120 * cusp)
        angles = centre + np.radians(np.linspace(-60, 60, n))
        base = len(vertices)
        for i, angle in enumerate(angles):
            post = i in (0, n - 1)
            vertices.append(
                [R_MM * np.cos(angle), R_MM * np.sin(angle), HEIGHT_MM if post else 0.0]
            )
            fixed.append(True)
        middle = len(vertices)
        radius = middle_radius_mm[cusp]
        vertices.append([radius * np.cos(centre), radius * np.sin(centre), HEIGHT_MM])
        fixed.append(False)
        triangles += [[middle, base + i, base + i + 1] for i in range(n - 1)]
        edges.append([base, middle, base + n - 1])
    count = len(vertices)
    return np.asarray(vertices) * 1e-3, {
        "triangles": np.asarray(triangles),
        "fixed_mask": np.asarray(fixed),
        "vertex_thickness_m": np.full(count, THICKNESS_M),
        "free_edge_vertex_ids": np.concatenate(edges),
        "free_edge_offsets": np.array([0, 3, 6, 9]),
    }


def test_a_symmetric_shell_closes_and_a_shell_with_a_short_cusp_leaves_a_named_gap():
    x, arrays = _shell()
    closed = valve_closure.describe(x, arrays)
    assert closed["gap_mm2_recomputed"] < valve_closure.WARN_MM2
    x, arrays = _shell(middle_radius_mm=(9.0, 0.0, 0.0))
    leaking = valve_closure.describe(x, arrays)
    assert leaking["gap_mm2_recomputed"] > 4 * valve_closure.REFUSE_MM2
    assert leaking["short_cusp"] == 0 and leaking["free_edge_min_over_max"] < 0.95
    assert sum(leaking["gap_sector_counts_60deg_from_minus_180"]) > 0
    assert leaking["gap_median_radius_mm"] < R_MM


def test_the_limits_refuse_above_five_and_warn_above_two_square_millimetres():
    assert valve_closure.REFUSE_MM2 == 5.0 and valve_closure.WARN_MM2 == 2.0
    assert [valve_closure.judge(m, m) for m in (0.3, 1.3, 2.0, 2.5, 5.0, 5.1, 50)] == [
        "pass",
        "pass",
        "pass",
        "warning",
        "warning",
        "refused",
        "refused",
    ]
    times = np.arange(1, 151) * valve_closure.STEP_S
    gaps = np.where(times < 0.05, 90.0, 0.4)  # a leaflet motion that settles within the window
    record = valve_closure.judge_valve(gaps, times)
    assert record["status"] == "pass" and record["gap_mm2_median_settled"] == pytest.approx(0.4)
    assert record["gap_mm2_first_step"] == 90.0 and record["steps"] == 150
    flutter = valve_closure.judge_valve(50 + 5 * np.sin(np.arange(150) * 1.2), times)
    assert flutter["status"] == "refused" and flutter["gap_mm2_max_settled"] > 54


def test_a_gap_that_is_not_a_number_is_refused_not_passed():
    times = np.arange(1, 151) * valve_closure.STEP_S
    assert valve_closure.judge(float("nan"), float("nan")) == "refused"
    assert valve_closure.judge(0.3, float("inf")) == "refused"
    record = valve_closure.judge_valve(np.full(150, np.nan), times)
    assert record["status"] == "refused"
    broken_late = np.full(150, 0.3)
    broken_late[100:] = np.nan  # the shell diverges after settling
    assert valve_closure.judge_valve(broken_late, times)["status"] == "refused"


def _stage(tmp_path, middle_radius_mm):
    ring = tmp_path / "ring-valves"
    ring.mkdir()
    ends = {}
    for valve, radii in zip(valve_closure.VALVES, middle_radius_mm, strict=True):
        x, arrays = _shell(radii)
        np.savez(ring / f"{valve}.npz", reference_vertices_m=x, **arrays)
        ends[valve] = x
    times = np.arange(1, 151) * valve_closure.STEP_S
    return times, ends


def test_the_record_has_every_valve_and_a_refusal_names_the_valve_and_the_short_cusp(tmp_path):
    times, ends = _stage(tmp_path, [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)])
    gaps = {"aortic": np.full(150, 0.3), "pulmonary": np.full(150, 1.0)}
    record = valve_closure.closure_test(tmp_path, series=(times, gaps, ends))
    assert record["status"] == "pass" and set(record["valves"]) == {"aortic", "pulmonary"}
    assert record["closing_pressure_pa"] == valve_closure.CLOSING_PRESSURE_PA
    assert record["valves"]["aortic"]["gap_mm2_median_settled"] == pytest.approx(0.3)
    assert "shape" not in record["valves"]["aortic"]
    json.dumps(record)  # the receipt stores it
    warned = valve_closure.closure_test(
        tmp_path, series=(times, {**gaps, "pulmonary": np.full(150, 3.0)}, ends)
    )
    assert warned["status"] == "warning" and warned["valves"]["pulmonary"]["status"] == "warning"

    (tmp_path / "bad").mkdir()
    times, ends = _stage(tmp_path / "bad", [(9.0, 0.0, 0.0), (0.0, 0.0, 0.0)])
    gaps = {"aortic": np.full(150, 50.0), "pulmonary": np.full(150, 0.4)}
    with pytest.raises(valve_closure.ValveClosureError) as refused:
        valve_closure.closure_test(tmp_path / "bad", series=(times, gaps, ends))
    error = refused.value
    assert error.gate == "valve_shell_closure" and "aortic" in str(error)
    assert "cusp 0 shortest" in str(error) and "residual gap of 50.0 mm2" in str(error)
    numbers = error.numbers
    assert numbers["status"] == "refused" and numbers["valves"]["pulmonary"]["status"] == "pass"
    shape = numbers["valves"]["aortic"]["shape"]
    assert shape["short_cusp"] == 0 and shape["free_edge_length_mm_per_cusp"][0] < 40


def test_the_valves_command_tests_the_final_shells_only_and_can_be_switched_off():
    class Args:
        def __init__(self, closure_test, scaled_from):
            self.closure_test, self.scaled_from = closure_test, scaled_from

    assert valves.closure_device(Args("off", "calibre")) is None
    assert (
        valves.closure_device(Args("auto", None)) is None
    )  # the calibre shells are not the beat's
