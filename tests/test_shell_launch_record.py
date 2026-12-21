"""The shell valves' launch record: how far the free vertices left the reference pose by the first
recorded frame, and when a wall certificate interval was redone."""

from types import SimpleNamespace

import numpy as np

from cardioforger.components.shell_heart_valves import ShellHeartValves


class _Runner:
    def __init__(self, redone):
        self._redone = redone

    def certificate_report(self):
        return {
            "intervals": 800,
            "intervals_redone_with_rebuild": len(self._redone),
            "queries_rebuilt": 528,
            "redone_interval_indices": list(self._redone),
            "worst_two_path_over_margin": 5.9,
        }

    def run(self):
        pass


def _valves(thrown):
    reference = np.zeros((6, 3))
    fixed = np.array([True, True, False, False, False, False])
    first = reference.copy()
    if thrown:
        first[2:] += [0.012, 0.0, 0.0]  # four free vertices 12 mm off
    entries = {
        "pulmonary": {
            "mesh": SimpleNamespace(vertices=reference, fixed=fixed, start_vertices=None),
            "frames": [first, first],
            "rounded": True,
            "run": _Runner([3, 7]).run,
        },
        "mitral": {
            "mesh": SimpleNamespace(vertices=reference, fixed=fixed, start_vertices=None),
            "frames": [reference.copy()],
            "rounded": False,
            "run": None,
        },
    }
    valves = object.__new__(ShellHeartValves)
    valves.valves = entries
    return valves


def test_a_valve_thrown_in_its_first_steps_shows_in_the_launch_record():
    rows = np.zeros((10, 10))
    rows[:, 0] = np.arange(10) * 0.001
    rows[:, -1] = np.arange(10) % 2 == 1  # frames at the odd rows
    record = _valves(thrown=True)._launch_record(rows)
    first = record["first_frame_displacement"]
    assert first["time_s"] == 0.001
    pulmonary = first["reference_pose_to_first_recorded_frame"]["pulmonary"]
    assert pulmonary["free_vertices"] == 4 and pulmonary["vertices_over_1mm"] == 4
    assert np.isclose(pulmonary["mean_mm"], 12.0) and np.isclose(pulmonary["max_mm"], 12.0)
    assert first["reference_pose_to_first_recorded_frame"]["mitral"]["max_mm"] == 0.0
    # the redone certificate intervals 3 and 7 are the steps at 3 ms and 7 ms
    assert record["redone_interval_times_s"] == {"pulmonary": [0.003, 0.007]}


def test_a_valve_that_stays_put_and_needs_no_redo_leaves_only_zero_displacements():
    rows = np.zeros((4, 10))
    rows[:, -1] = 1.0
    valves = _valves(thrown=False)
    valves.valves["pulmonary"]["run"] = _Runner([]).run
    record = valves._launch_record(rows)
    assert (
        record["first_frame_displacement"]["reference_pose_to_first_recorded_frame"]["pulmonary"][
            "max_mm"
        ]
        == 0.0
    )
    assert "redone_interval_times_s" not in record
