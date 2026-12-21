"""The native-clearance criterion of the coronary QA gate: the fit's clearing, CPU, at rest."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.anatomy import coronary_v2 as C
from cardioforger.anatomy import pericardium_v2_prepare as P
from cardioforger.anatomy.vascular import Junction, Segment, VascularNetwork
from cardioforger.components.ct_mesh import coronary_qa

STEP = 0.0005
WALL = 40  # native label of the aortic root wall


def _ids(label=WALL, centre=(0.0, 0.0, 0.0), radius=0.006):
    axis = np.arange(-0.02, 0.02, STEP)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    inside = (x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2 < radius**2
    return np.where(inside, label, 0).astype(np.int32)


def _clearance(ids):
    return C.NativeClearance.from_raster(
        lambda low, high, step: (ids, np.array([-0.02] * 3)),
        [-0.02] * 3,
        [0.02] * 3,
        STEP,
        device="cpu",
    )


class _Tube:
    def __init__(self, edge):
        self.edge = edge

    def dense(self, step_m):
        pts = np.asarray(self.edge.points_m)
        length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        return SimpleNamespace(s=torch.as_tensor(np.arange(0.0, length + step_m, step_m)))

    def sample(self, control, dense):
        pts = np.asarray(self.edge.points_m)
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        s = np.minimum(dense.s.numpy(), arc[-1])
        return torch.as_tensor(np.stack([np.interp(s, arc, pts[:, k]) for k in range(3)], 1)), 0


class _Layer:
    def __init__(self, network):
        self.network = network
        self.tubes = [_Tube(e) for e in network.segments.values()]

    def controls(self, frame):
        return [None] * len(self.tubes)


def _tree(points):
    points = np.asarray(points, float)
    nodes = {
        "left_ostium": Junction("left_ostium", points[0], "o"),
        "end": Junction("end", points[-1], "e"),
    }
    edge = Segment(
        "left_main", "left_main", "left_main", "coronary_artery", "left_ostium", "end",
        points, np.full(len(points), 0.001), 0.0003, "test",
    )  # fmt: skip
    return VascularNetwork(nodes, {"left_main": edge}, {}).validate()


def _checks(points, ids):
    clear = _clearance(ids)
    network = _tree(points)
    detail = []
    entry = {"segment": "left_main", "radius_m": 0.001}
    # the ostial edge starts outside the wall: its opening is the 3 mm of the rule
    report = C.tree_checks(_Layer(network), [None], [clear], [entry], step_m=STEP, detail=detail)
    return report["left_main"], detail


def test_a_tube_clear_of_the_wall_has_no_sample_inside_native_parts():
    line = [[0.012, 0.0, z] for z in np.linspace(-0.012, 0.012, 25)]  # 6 mm from the ball's skin
    row, detail = _checks(line, _ids())
    assert row["samples_inside_native_beyond_ostium"] == 0 and detail == []
    assert row["min_clearance_beyond_ostium_mm"] > 0.3


def test_a_tube_grazing_the_label_40_wall_beyond_the_opening_is_counted_with_its_part():
    # a tube that crosses a wall ball at its start (the opening: it leaves it and has 3 mm more) and
    # then runs through a second wall ball 13 mm further on
    line = [[0.0, 0.0, z] for z in np.linspace(-0.014, 0.014, 57)]
    ids = np.maximum(
        _ids(centre=(0, 0, -0.008), radius=0.003), _ids(centre=(0, 0, 0.008), radius=0.003)
    )
    row, detail = _checks(line, ids)
    assert row["samples_inside_native_beyond_ostium"] > 0
    assert row["min_clearance_beyond_ostium_mm"] < 0.0
    assert {d["part_id"] for d in detail} == {WALL}
    assert all(d["tree"] == "left_main" and d["segment"] == "left_main" for d in detail)
    assert len(detail) == row["samples_inside_native_beyond_ostium"]


def test_the_detail_changes_nothing_in_the_report():
    line = [[0.0, 0.0, z] for z in np.linspace(-0.014, 0.014, 57)]
    ids = np.maximum(
        _ids(centre=(0, 0, -0.008), radius=0.003), _ids(centre=(0, 0, 0.008), radius=0.003)
    )
    with_detail, _ = _checks(line, ids)
    clear, entry = _clearance(ids), {"segment": "left_main", "radius_m": 0.001}
    plain = C.tree_checks(_Layer(_tree(line)), [None], [clear], [entry], step_m=STEP)
    assert plain["left_main"] == with_detail


def test_the_part_at_a_point_is_the_voxel_label_and_zero_outside_the_raster():
    clear = _clearance(_ids(label=34, radius=0.004))
    got = clear.part_at(np.array([[0.0, 0.0, 0.0], [0.015, 0.0, 0.0], [0.5, 0.0, 0.0]]))
    assert got.tolist() == [34, 0, 0]


def test_the_criterion_is_not_evaluated_when_the_lift_outcome_fails_first():
    record = coronary_qa.native_clearance(None, (None, None), None)
    assert record["pass"] is False and record["evaluated"] is False


def test_the_criterion_calls_the_fits_own_stage_and_the_fit_calls_it_too():
    assert "P.clear_and_attach(" in inspect.getsource(coronary_qa.native_clearance)
    assert "clear=False" in inspect.getsource(coronary_qa.native_clearance)
    assert "clear_and_attach(" in inspect.getsource(P.compose_placed_heart)
    assert "C.clear_native(" not in inspect.getsource(P.compose_placed_heart)


def test_a_seed_whose_native_clearance_fails_is_named_with_its_numbers():
    outcome = {
        "qa": {
            "criteria": {
                "native_clearance": {
                    "pass": False,
                    "evaluated": True,
                    "trees": {
                        "left_main": {
                            "samples_inside": 18,
                            "length_inside_mm": 9.0,
                            "min_clearance_mm": -1.367,
                        }
                    },
                }
            }
        }
    }
    text = coronary_qa._why(outcome)
    assert "native_clearance" in text and "left_main 18 samples" in text and "-1.37 mm" in text


def _fake_stage(inside_before, inside_after, clearance=-0.8):
    """A stand-in of the fit's stage: the checks it returns without and with clearing."""

    def row(n):
        return {
            "samples_inside_native_beyond_ostium": n,
            "length_inside_native_beyond_ostium_mm": 0.5 * n,
            "min_clearance_beyond_ostium_mm": (clearance if n else 0.4),
            "ostium_opening_length_mm": 3.0,
        }

    def stage(*arguments, clear=True, detail=None, **keywords):
        n = inside_after if clear else inside_before
        if detail is not None:
            detail.extend(
                {
                    "tree": "left_main",
                    "segment": "left_main",
                    "arc_mm": 50.0 + i,
                    "part_id": 40,
                    "clearance_mm": -0.2,
                    "frame": 0,
                    "point_m": [0, 0, 0],
                }
                for i in range(n)
            )
        arguments[5]["clearing"] = {"worst_deficit_mm_by_iteration": [0.5, 0.01]}
        checks = {"rca.1": row(0), "left_main": row(n)}
        return arguments[4], {"status": "verified_limited"}, None, {}, [{"segment": "x"}], checks

    return stage


def _state():
    template = SimpleNamespace(context={})
    lifted = SimpleNamespace(metadata={})
    return {
        "lifted": lifted,
        "lift": {},
        "verdict": {"status": "verified_limited"},
        "takeoffs": (),
        "template": template,
        "parts": None,
        "placed": np.zeros((4, 3)),
        "recipe": None,
        "surface": SimpleNamespace(),
        "audit": lambda network: None,
        "heart_scale": 0.9,
    }


def test_the_gate_is_the_lifted_tree_before_any_clearing_and_the_clearing_is_report_only(
    monkeypatch,
):
    monkeypatch.setattr(P, "clear_and_attach", _fake_stage(inside_before=6, inside_after=0))
    monkeypatch.setattr(C, "SurfaceHeight", lambda surface: surface)
    record = coronary_qa.native_clearance(None, (None, None), _state())
    assert record["pass"] is False  # inside before the clearing: the clearing hides it
    assert record["trees"]["left_main"]["samples_inside"] == 6
    assert record["trees"]["left_main"]["parts_of_the_samples"] == {"40": 6}
    assert record["trees"]["left_main"]["path_mm_along_segment"] == [50.0, 55.0]
    after = record["after_rest_clearing_report_only"]
    assert after["trees"]["left_main"]["samples_inside"] == 0
    assert after["clearing_iterations"] == 2 and after["clearing_final_worst_deficit_mm"] == 0.01


def test_a_tree_clear_before_the_clearing_passes_whatever_the_clearing_then_does(monkeypatch):
    monkeypatch.setattr(P, "clear_and_attach", _fake_stage(inside_before=0, inside_after=3))
    monkeypatch.setattr(C, "SurfaceHeight", lambda surface: surface)
    record = coronary_qa.native_clearance(None, (None, None), _state())
    assert record["pass"] is True and record["evaluated"] is True
    assert record["after_rest_clearing_report_only"]["trees"]["left_main"]["samples_inside"] == 3


def test_a_shallow_deficit_is_a_warning_and_a_deep_one_a_refusal(monkeypatch):
    monkeypatch.setattr(C, "SurfaceHeight", lambda surface: surface)
    monkeypatch.setattr(P, "clear_and_attach", _fake_stage(4, 0, clearance=-0.2))
    shallow = coronary_qa.native_clearance(None, (None, None), _state())
    assert shallow["pass"] is True
    assert shallow["trees"]["left_main"]["verdict"] == "warn"
    assert list(shallow["warnings"]) == ["left_main"]
    assert shallow["trees"]["rca.1"]["verdict"] == "clear"
    monkeypatch.setattr(P, "clear_and_attach", _fake_stage(4, 0, clearance=-0.31))
    deep = coronary_qa.native_clearance(None, (None, None), _state())
    assert deep["pass"] is False and deep["trees"]["left_main"]["verdict"] == "refuse"
    assert coronary_qa.NATIVE_REFUSE_DEPTH_MM == 0.3


def test_a_cleared_screen_the_layer_refuses_fails_the_tree_by_name_and_does_not_abort(monkeypatch):
    """The clearing at rest can leave a screen that is not verified_limited, which the tree layer
    refuses to be built on (hearts 823 with wall-aware-v2 and 847 relax 2 seed 2): the tree fails
    the criterion with the reason named, the selection goes on."""
    calls = []

    def clear_and_attach(*args, **kwargs):
        calls.append(kwargs.get("clear", True))
        if kwargs.get("clear", True):
            raise ValueError("Coronary tree requires its recorded geometry screen")
        return None, {}, None, {}, [{"segment": "left_main"}], {}

    monkeypatch.setattr(P, "clear_and_attach", clear_and_attach)
    monkeypatch.setattr(C, "SurfaceHeight", lambda surface: None)
    state = {
        "lifted": SimpleNamespace(metadata={}),
        "verdict": {},
        "template": SimpleNamespace(context={}),
        "parts": None,
        "placed": np.zeros((2, 3)),
        "takeoffs": None,
        "surface": None,
        "audit": lambda network: None,
        "recipe": {},
        "lift": {"clearing": {"worst_deficit_mm_by_iteration": [0.1]}},
        "heart_scale": 1.0,
    }
    record = coronary_qa.native_clearance(None, (None, None), state)
    assert calls == [False, True]
    assert record["pass"] is False and record["evaluated"] is True  # fails by name, no crash
    assert record["cleared_screen_verified"] is False
    assert record["after_rest_clearing_report_only"]["evaluated"] is False
    assert "geometry screen" in record["after_rest_clearing_report_only"]["why"]
    outcome = {"qa": {"criteria": {"native_clearance": record}}}
    assert "screen after the clearing at rest is not verified" in coronary_qa._why(outcome)


def test_an_ostial_segment_that_never_leaves_the_heart_has_no_first_exit_and_is_named():
    import pytest

    line = [[0.0, 0.0, z] for z in np.linspace(-0.004, 0.004, 17)]  # inside the 6 mm wall ball
    clear, entry = _clearance(_ids()), {"segment": "left_main", "radius_m": 0.001}
    with pytest.raises(C.OstialEdgeNeverExits, match="no first exit"):
        C.tree_checks(_Layer(_tree(line)), [None], [clear], [entry], step_m=STEP)
    assert issubclass(C.OstialEdgeNeverExits, ValueError)


def test_the_criterion_fails_such_a_tree_by_name_instead_of_crashing(monkeypatch):
    def clear_and_attach(*args, **kwargs):
        raise C.OstialEdgeNeverExits("the ostial segment rca.1 stays inside the native heart")

    monkeypatch.setattr(P, "clear_and_attach", clear_and_attach)
    monkeypatch.setattr(C, "SurfaceHeight", lambda surface: None)
    state = {
        "lifted": SimpleNamespace(metadata={}),
        "verdict": {},
        "template": SimpleNamespace(context={}),
        "parts": None,
        "placed": np.zeros((2, 3)),
        "takeoffs": None,
        "surface": None,
        "audit": lambda network: None,
        "recipe": {},
        "lift": {"clearing": {"worst_deficit_mm_by_iteration": [0.1]}},
        "heart_scale": 1.0,
    }
    record = coronary_qa.native_clearance(None, (None, None), state)
    assert record["pass"] is False and record["evaluated"] is True
    assert "rca.1" in record["ostial_segment_never_exits"]
    outcome = {"qa": {"criteria": {"native_clearance": record}}}
    assert "stays inside the native heart" in coronary_qa._why(outcome)


def test_a_tree_with_no_sample_in_any_clearance_field_is_unknown_not_clear():
    line = [[0.5, 0.0, z] for z in np.linspace(-0.012, 0.012, 25)]  # far outside the raster
    clear = _clearance(_ids())
    entry = {"segment": "left_main", "radius_m": 0.001}
    with pytest.raises(C.ClearanceNotMeasured, match="left_main"):
        C.tree_checks(_Layer(_tree(line)), [None], [clear], [entry], step_m=STEP)


def test_clearing_an_ostial_edge_that_never_leaves_the_heart_is_the_named_error():
    ids = _ids(radius=0.019)  # the whole 24 mm line lies inside the native ball
    line = [[0.0, 0.0, z] for z in np.linspace(-0.012, 0.012, 25)]
    clear = _clearance(ids)
    with pytest.raises(C.OstialEdgeNeverExits, match="left_main"):
        C.clear_native(
            _tree(line), lambda network: _Layer(network), [None], [clear],
            lambda p: (np.full(len(p), 50.0), np.tile([0.0, 0.0, 1.0], (len(p), 1))),
            rounds=1, inner=1, step_m=STEP,
        )  # fmt: skip


def test_rest_native_fields_reused_only_on_same_box_and_fixed_frames(monkeypatch):
    calls = []

    def fake_raster(parts, frame, device):
        def raster(low, high, step):
            calls.append((parts, frame, device, low, high, step))
            return np.zeros((4, 4, 4), np.int32), low

        return raster

    monkeypatch.setattr(P, "native_raster", fake_raster)
    lo, hi = (0.0, 0.0, 0.0), (0.02, 0.02, 0.02)
    frames = [np.zeros((5, 3)), np.ones((5, 3))]
    measured = P.native_clearance_fields("one", frames, "cpu")
    original = measured(lo, hi)
    assert measured(lo, hi) is original
    assert len(calls) == 2
    assert calls[0][1] is frames[0] and calls[1][1] is frames[1]
    np.testing.assert_array_equal(calls[0][3], np.asarray(lo) - 0.012)
    np.testing.assert_array_equal(calls[0][4], np.asarray(hi) + 0.012)
    assert measured(lo, (0.02, 0.02, 0.021)) is not original
    assert len(calls) == 4
    assert P.native_clearance_fields("two", frames, "cpu")(lo, hi) is not original
    assert len(calls) == 6
