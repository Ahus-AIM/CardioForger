"""Pose of the coronary-sinus stub chosen by free space ahead of its end ring.

The stub stage (``cs_stub.build_cs_stub``) turns the stub from the bore axis into the local groove
tangent. On a heart fitted from the template the groove can run at the ring: the end ring then
faces tissue and no vein of the sinus calibre can leave it (464: the free depth along the ring
axis is 1 mm; the bounded-arc ring rule needs a tube of the vessel radius). The stub's turn angle
and the plane of its arc (``turn_deg``, ``roll_deg`` of ``CSStubParameters``) are free within the
stage's own gates, so the pose is a choice: the default pose first, then poses in order of their
deviation from it, and the first whose stage gates pass and whose ring has an exit clearance of at
least ``min_exit_clearance_mm`` is taken. The exit clearance is the best, over directions around
the ring axis, of the clearance of a tube of the vessel radius that leaves the ring tangent to its
axis on an arc of curvature x radius ``bend`` and length ``length_mm``: a vein-sized
bounded-curvature way out. It does not need the coronary tree."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import coronary_terminal as T
from .cs_stub import StubGateError

DEFAULT_TURNS = (None, 72.0, 78.0, 84.0, 96.0, 102.0, 107.0)
DEFAULT_ROLLS = (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0, -40.0, 40.0, -50.0, 50.0, -60.0, 60.0)


def ring_exit_clearance(
    field, centre, axis, radius, *, length_mm=10.0, bend=0.4, azimuths=24, delta_mm=None
):
    """Best clearance (mm, negative: the tube is inside tissue) of a tube of ``radius`` leaving the
    ring tangent to ``axis`` on a circular arc of curvature x radius ``bend`` and length
    ``length_mm``, over ``azimuths`` directions of the arc's plane. The tube surface counts in
    front of the ring plane only (behind it is the stub lumen), as in the bounded-arc ring rule."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    centre = np.asarray(centre, float)
    bend_radius = radius / bend
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(axis, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    delta = 1.5 * float(field.h) if delta_mm is None else delta_mm
    s = np.linspace(0, length_mm, 60)
    best = -np.inf
    for azimuth in np.linspace(0, 2 * np.pi, azimuths, endpoint=False):
        direction = np.cos(azimuth) * e1 + np.sin(azimuth) * e2
        x = (
            centre
            + (bend_radius * np.sin(s / bend_radius))[:, None] * axis
            + (bend_radius * (1 - np.cos(s / bend_radius)))[:, None] * direction
        )
        surface = T._ring_samples(x, np.full(len(x), float(radius)), centre, axis, delta)
        best = max(best, float(field(surface).min()))
    return best


def check_exit_bound(field, ring, minimum):
    """Reject an impossible exit before tetrahedralizing the stub.

    WithStub takes the pointwise minimum with the wall field. The same sampled
    arcs in the unmodified field therefore give an upper bound, including after
    taking the minimum on each arc and the maximum over directions.
    """
    bound = ring_exit_clearance(
        field, ring["c"], ring["axis"], float(ring["r_in"]) - float(ring["margin_mm"])
    )
    if bound < minimum:
        raise StubGateError(
            "exit_bound",
            f"clearance at most {bound:.6g} mm (need {minimum:g} mm)",
            dict(exit_upper_bound_mm=bound, ring=ring),
        )


class WithStub:
    """A solid field with the candidate stub added: its free boundary (outer wall, lumen, end
    annulus) is solid out to half the wall thickness from the sampled surface."""

    def __init__(self, field, heart, wall_mm=1.0):
        self.field, self.h, self.half = field, field.h, 0.5 * wall_mm
        self.tree = cKDTree(T.stub_wall_points(heart))

    def __call__(self, points):
        return np.minimum(self.field(points), self.tree.query(points)[0] - self.half)


def pose_candidates(turns=DEFAULT_TURNS, rolls=DEFAULT_ROLLS):
    """(turn_deg or None, roll_deg), the default pose first, then by deviation from it (roll,
    then turn away from 90 degrees)."""
    poses = [(t, r) for r in rolls for t in turns]
    return sorted(poses, key=lambda p: (abs(p[1]), 0 if p[0] is None else abs(p[0] - 90.0) + 1e-3))


def choose_stub_pose(
    prestub, field, build, parameters, *, min_exit_clearance_mm=0.0, candidates=None, log=print
):
    """Stub of the first pose that passes the stage gates and has an exit clearance of at least
    ``min_exit_clearance_mm``. ``field``: solid field (callable with ``h``) of the heart without
    the stub; ``build(prestub, parameters)`` returns (mesh, report) or raises ``StubGateError``;
    ``parameters`` a ``CSStubParameters``. Returns (mesh, report, record); the record lists every
    pose tried with its outcome (a pose that was not the default is a recorded choice)."""
    from dataclasses import replace

    tried = []
    for turn, roll in candidates if candidates is not None else pose_candidates():
        row = dict(turn_deg=turn, roll_deg=roll)
        try:
            mesh, report = build(prestub, replace(parameters, turn_deg=turn, roll_deg=roll))
        except StubGateError as error:
            if error.gate == "exit_bound":
                row.update(error.numbers)
            tried.append(dict(row, outcome=f"refused {error.gate}"))
            continue
        if report["new_below_floor"]:
            tried.append(dict(row, outcome=f"{report['new_below_floor']} tets below the floor"))
            continue
        ring = report["end_ring"]
        clearance = ring_exit_clearance(
            WithStub(field, mesh),
            ring["c"],
            ring["axis"],
            float(ring["r_in"]) - float(ring["margin_mm"]),
        )
        row = dict(
            row, exit_clearance_mm=clearance, ring=ring, wall_gap_mm=report["min_gated_gap_mm"]
        )
        if clearance >= min_exit_clearance_mm:
            tried.append(dict(row, outcome="chosen"))
            log("cs_stub pose", row)
            return mesh, report, dict(chosen=row, tried=tried)
        tried.append(dict(row, outcome="no exit"))
    raise StubGateError("pose", "no stub pose has a free exit", dict(tried=tried))
