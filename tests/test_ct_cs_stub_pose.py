"""Stub pose chosen by the free space ahead of its end ring."""

import numpy as np
import pytest

from cardioforger.components.ct_mesh import cs_stub
from cardioforger.components.ct_mesh import cs_stub_pose as P


class Field:
    h = 0.3

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, points):
        return self.fn(np.asarray(points, float))


FREE = Field(lambda p: np.full(len(p), 50.0))
WALL_AHEAD = Field(lambda p: 3.0 - p[:, 2])  # tissue beyond z = 3, the ring at the origin faces +z


def test_the_exit_clearance_is_positive_in_free_space_and_negative_facing_a_wall():
    centre, axis = [0.0, 0, 0], [0.0, 0, 1.0]
    assert P.ring_exit_clearance(FREE, centre, axis, 4.0) > 40
    assert P.ring_exit_clearance(WALL_AHEAD, centre, axis, 4.0) < 0


def test_an_exit_to_the_side_counts_when_the_axis_ahead_is_blocked():
    # tissue ahead of the ring except where x < -0.5: only an arc turning towards -x gets out
    def free_side(p):
        return np.where(p[:, 0] < -0.5, 50.0, 3.0 - p[:, 2])

    centre, axis = [0.0, 0, 0], [0.0, 0, 1.0]
    assert P.ring_exit_clearance(Field(free_side), centre, axis, 1.0, length_mm=14.0) > 0
    assert P.ring_exit_clearance(WALL_AHEAD, centre, axis, 1.0, length_mm=14.0) < 0


def test_candidate_poses_start_at_the_default_and_move_away_from_it():
    poses = P.pose_candidates()
    assert poses[0] == (None, 0.0)
    deviation = [abs(r) for _, r in poses]
    assert deviation == sorted(deviation)
    assert len(set(poses)) == len(poses)


def _heart():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float) * 1e-3
    return dict(nodes=nodes, cells=np.array([[0, 1, 2, 3]]), groups=np.array(["CS"]))


def test_the_first_pose_with_a_free_exit_is_chosen_and_every_try_is_recorded():
    seen = []

    def build(mesh, prm):
        seen.append((prm.turn_deg, prm.roll_deg))
        if prm.roll_deg == 0.0 and prm.turn_deg is not None:
            raise cs_stub.StubGateError("gap", "wall too close", {})
        # the ring faces +z unless the pose is rolled by -30: then it faces +x (free)
        axis = [1.0, 0, 0] if prm.roll_deg == -30.0 else [0.0, 0, 1.0]
        ring = dict(c=[0.0, 0, 0], axis=axis, r_in=4.15, margin_mm=0.15)
        return _heart(), dict(new_below_floor=0, end_ring=ring, min_gated_gap_mm=1.0)

    def field(points):
        p = np.asarray(points, float)
        return np.where(p[:, 0] > 0.4, 50.0, 3.0 - p[:, 2])  # free only in front of an +x ring

    _, _, record = P.choose_stub_pose(
        None, Field(field), build, cs_stub.CSStubParameters(), min_exit_clearance_mm=0.0,
        log=lambda *a: None,
    )  # fmt: skip
    assert record["chosen"]["roll_deg"] == -30.0
    outcomes = [t["outcome"] for t in record["tried"]]
    assert outcomes[0] == "no exit" and "refused gap" in outcomes and outcomes[-1] == "chosen"
    assert seen[0] == (None, 0.0)  # the default pose is always tried first


def test_no_pose_with_a_free_exit_is_a_named_refusal():
    def build(mesh, prm):
        ring = dict(c=[0.0, 0, 0], axis=[0.0, 0, 1.0], r_in=4.15, margin_mm=0.15)
        return _heart(), dict(new_below_floor=0, end_ring=ring, min_gated_gap_mm=1.0)

    with pytest.raises(cs_stub.StubGateError, match="pose") as refusal:
        P.choose_stub_pose(None, WALL_AHEAD, build, cs_stub.CSStubParameters(),
                           candidates=[(None, 0.0), (72.0, 0.0)], log=lambda *a: None)  # fmt: skip
    assert len(refusal.value.numbers["tried"]) == 2


def test_only_a_strictly_impossible_exit_is_screened():
    ring = dict(c=[0.0, 0, 0], axis=[0.0, 0, 1.0], r_in=4.15, margin_mm=0.15)
    with pytest.raises(cs_stub.StubGateError, match="exit_bound") as error:
        P.check_exit_bound(WALL_AHEAD, ring, 0.0)
    upper = error.value.numbers["exit_upper_bound_mm"]
    actual = P.ring_exit_clearance(P.WithStub(WALL_AHEAD, _heart()), ring["c"], ring["axis"], 4.0)
    assert actual <= upper < 0
    P.check_exit_bound(WALL_AHEAD, ring, upper)
    P.check_exit_bound(FREE, ring, 0.0)


def test_clearance_bound_can_skip_a_build_but_never_approve_a_pose(monkeypatch):
    ring = dict(c=[0.0, 0, 0], axis=[0.0, 0, 1.0], r_in=4.15, margin_mm=0.15)
    built = []

    def build(mesh, prm):
        P.check_exit_bound(WALL_AHEAD if prm.turn_deg is None else FREE, ring, 0.0)
        built.append(prm.turn_deg)
        return _heart(), dict(new_below_floor=0, end_ring=ring, min_gated_gap_mm=1.0)

    # Even after passing the bound, the actual stub wall can obstruct the exit.
    monkeypatch.setattr(P, "WithStub", lambda field, mesh: WALL_AHEAD)
    with pytest.raises(cs_stub.StubGateError, match="pose") as error:
        P.choose_stub_pose(
            None, FREE, build, cs_stub.CSStubParameters(), candidates=[(None, 0.0), (72.0, 0.0)]
        )
    first, second = error.value.numbers["tried"]
    assert first["outcome"] == "refused exit_bound" and first["exit_upper_bound_mm"] < 0
    assert built == [72.0] and second["outcome"] == "no exit"


@pytest.mark.parametrize("below_floor", [0, 1])
def test_cut_junction_only_changes_diagonal_after_bad_elements(below_floor):
    from cardioforger.components.ct_mesh import stub_pose_stage

    attempts = []

    def fit(reverse):
        attempts.append(reverse)
        return reverse, dict(new_below_floor=0 if reverse else below_floor)

    swapped, report = stub_pose_stage._fit_junction(fit)
    assert attempts == ([False, True] if below_floor else [False])
    assert not report["new_below_floor"]
    assert swapped == bool(below_floor)
    if swapped:
        assert report["junction_retriangulation"]["original_below_floor"] == below_floor
