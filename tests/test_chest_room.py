"""The room rule of ``--chest-scale auto`` (chest_room): the search and its records."""

import pytest

from cardioforger.anatomy import chest_room as room
from cardioforger.anatomy.chest_scale import Similarity


def table(passing):
    """``evaluate`` of a heart whose room is sufficient exactly at the scales in ``passing``."""

    def evaluate(scale):
        ok = any(abs(scale - p) < 1e-9 for p in passing)
        return {
            "deepest_yield_mm": 4.0 if ok else 9.0,
            "sac_violators": 1 if ok else 12,
            "yielding_nodes": 1,
        }

    return evaluate


def test_every_heart_starts_at_the_similarity_of_the_accepted_configuration():
    assert pytest.approx(1.0 / 0.90) == room.BASE_SCALE
    assert room.candidates() == [room.BASE_SCALE, 1.15, 1.20]
    chosen, reason, rows = room.choose_scale(table([room.BASE_SCALE, 1.15]))
    assert (chosen, reason, len(rows)) == (room.BASE_SCALE, "base", 1)


def test_a_heart_without_room_at_the_base_moves_up_the_ladder_and_never_below_it():
    chosen, reason, rows = room.choose_scale(table([1.15, 1.20]))
    assert (chosen, reason) == (1.15, "room")
    assert [r["chest_scale"] for r in rows] == [room.BASE_SCALE, 1.15]
    chosen, reason, rows = room.choose_scale(table([1.20]))
    assert (chosen, reason, len(rows)) == (1.20, "room", 3)
    assert min(r["chest_scale"] for r in rows) == room.BASE_SCALE


def test_a_heart_without_room_anywhere_is_fitted_at_the_bound_and_the_deficit_is_known():
    chosen, reason, rows = room.choose_scale(table([]))
    assert (chosen, reason, len(rows)) == (1.20, "bound_with_deficit", 3)
    assert not any(r["sufficient"] for r in rows)


def test_the_limits_are_the_accepted_defaults_own_room():
    # 8.0 mm of the accepted configuration, in the chest scaled by 1/0.90: 8.0 / 0.90
    assert pytest.approx(8.0 / 0.90 + room.POSE_REPEAT_MM) == room.DEEPEST_YIELD_MM
    assert room.sufficient({"deepest_yield_mm": 8.99, "sac_violators": 8})  # case 250 at 1.1111
    assert not room.sufficient({"deepest_yield_mm": 9.2, "sac_violators": 8})
    assert not room.sufficient({"deepest_yield_mm": 3.8, "sac_violators": 9})
    assert "case 250" in room.BASIS and "0.90" in room.BASIS


def test_the_confirmation_is_recorded_from_the_pose_report_and_nothing_is_rescaled():
    similarity = Similarity(1.1, (0.0, 0.0, 0.0), {"kind": "auto-room", "room": {}})
    room.confirm(
        similarity,
        {"swept": {"sac_margin_violated_nodes": 1, "to_be_accommodated": {
            "min_native_yielding_distance_mm": -4.0, "native_nodes_inside_yielding_set": 700}}},
    )  # fmt: skip
    confirmed = similarity.rule["room"]["confirmed"]
    assert (
        confirmed["sufficient"] and confirmed["deepest_yield_mm"] == 4.0 and similarity.scale == 1.1
    )


@pytest.mark.parametrize(
    "report",
    [
        {},  # no swept frames at all
        {"swept": {"sac_margin_violated_nodes": 1}},  # no yielding set
        {"swept": {"to_be_accommodated": {"min_native_yielding_distance_mm": -4.0}}},  # no sac
    ],
)
def test_missing_swept_data_reads_unknown_and_does_not_confirm(report):
    similarity = Similarity(1.1, (0.0, 0.0, 0.0), {"kind": "auto-room", "room": {}})
    room.confirm(similarity, report)
    confirmed = similarity.rule["room"]["confirmed"]
    assert confirmed["sufficient"] is None
    assert confirmed["unknown_because_missing"]


def test_a_missing_measure_is_not_room_in_the_search_either():
    assert not room.sufficient({"deepest_yield_mm": None, "sac_violators": 0})
    assert not room.sufficient({"deepest_yield_mm": 1.0, "sac_violators": None})
    _chosen, reason, rows = room.choose_scale(
        lambda scale: {"deepest_yield_mm": None, "sac_violators": 0, "yielding_nodes": None}
    )
    assert reason == "bound_with_deficit" and not any(r["sufficient"] for r in rows)
