"""The fit record names the accommodation map's stated limits as flags with measured values."""

import numpy as np
import torch

from cardioforger.anatomy import accommodation as ac


def _map(audit, shift=2.0, visible=True):
    lattice = ac.Lattice.around([0, 0, 0], [30, 30, 30], 3.0, 6.0)
    grid = np.indices(lattice.shape).astype(np.float32) * lattice.spacing
    bump = np.exp(-(((grid - 18.0) ** 2).sum(0)) / (2 * 8.0**2)).astype(np.float32)
    forward = torch.zeros((3, *lattice.shape))
    forward[0] = torch.as_tensor(shift * bump)
    inverse = -forward  # not the exact inverse: the round trip is a small positive number
    out = ac.Accommodation(lattice, forward, inverse, ac.AccommodationSettings(), audit, "cpu")
    if visible:
        out.visible_cells = torch.ones(lattice.shape, dtype=torch.bool)
    return out


def test_a_jacobian_below_and_a_stretch_above_the_limit_are_named_with_their_values():
    audit = {"regularity": {"visible": {"min_determinant": 0.192, "max_principal_stretch": 3.06}}}
    flags = _map(audit).limit_flags()
    assert flags["jacobian_below_limit"] is True and flags["stretch_above_limit"] is True
    assert (
        flags["visible_min_determinant"] == 0.192 and flags["visible_max_principal_stretch"] == 3.06
    )
    assert flags["min_jacobian_limit"] == 0.2 and flags["max_stretch_limit"] == 3.0
    assert flags["round_trip_worst_mm"] > 0.0
    assert 0.0 < flags["round_trip_p99_mm"] <= flags["round_trip_worst_mm"]
    assert flags["round_trip_all_moving_worst_mm"] >= flags["round_trip_worst_mm"]


def test_a_map_inside_the_limits_reads_false_and_one_without_visible_cells_reads_unknown():
    inside = {"regularity": {"visible": {"min_determinant": 0.23, "max_principal_stretch": 2.7}}}
    flags = _map(inside).limit_flags()
    assert flags["jacobian_below_limit"] is False and flags["stretch_above_limit"] is False
    for audit in ({}, {"regularity": {}}, {"regularity": {"visible": {"cells": 0}}}):
        flags = _map(audit).limit_flags()
        assert flags["jacobian_below_limit"] is None and flags["stretch_above_limit"] is None


def test_the_identity_map_has_no_moving_cell_and_the_round_trip_is_unknown():
    flags = _map({}, shift=0.0).limit_flags()
    assert flags["round_trip_worst_mm"] is None and flags["round_trip_p99_mm"] is None
    assert flags["round_trip_all_moving_worst_mm"] is None


def test_without_a_visible_mask_the_rendered_round_trip_is_unknown_not_zero():
    flags = _map({}, visible=False).limit_flags()
    assert flags["round_trip_worst_mm"] is None and flags["round_trip_p99_mm"] is None
    assert flags["round_trip_all_moving_worst_mm"] > 0.0
