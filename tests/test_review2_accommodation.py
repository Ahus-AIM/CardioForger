"""Second review (9 December 2026): accommodation map checks that could not fail on bad input."""

import numpy as np
import pytest
import torch

from cardioforger.anatomy import accommodation as ac


def _sphere(lattice, centre, radius):
    grid = np.indices(lattice.shape).astype(float) * lattice.spacing
    grid += np.array(lattice.origin)[:, None, None, None]
    distance = np.sqrt(((grid - np.array(centre)[:, None, None, None]) ** 2).sum(0)) - radius
    return ac.GridField(distance, lattice.origin, lattice.spacing, "cpu")


def _problem(landmark_target):
    lattice = ac.Lattice.around([0, 0, 0], [30, 30, 30], 3.0, 6.0)
    landmarks = ac.Landmarks.empty().extend([[10, 10, 10.0]], [landmark_target], 1.0, "x")
    return lattice, ac.Problem(
        lattice,
        {"p": _sphere(lattice, [15, 15, 15], 8)},
        {"t": _sphere(lattice, [17, 15, 15], 8)},
        [("p", "t", 1.0)],
        landmarks,
    )


def _stepped(landmark_target):
    lattice, problem = _problem(landmark_target)
    settings = ac.AccommodationSettings()
    builder = ac._Builder(problem, settings, "cpu")
    builder.step()
    return lattice, settings, builder


def test_non_finite_landmark_is_refused_not_stored_as_a_map():
    """A NaN landmark gave a NaN forward field, ``regularity`` counted 0 moving cells and nothing
    failed: the map must refuse non-finite displacement fields."""
    lattice, settings, builder = _stepped([float("nan"), 12.0, 10.0])
    assert not bool(torch.isfinite(builder.forward).all())
    with pytest.raises(ValueError, match="non-finite"):
        ac.Accommodation(lattice, builder.forward, builder.inverse, settings, device="cpu")


def test_finite_map_is_accepted():
    lattice, settings, builder = _stepped([12.0, 12.0, 10.0])
    acc = ac.Accommodation(lattice, builder.forward, builder.inverse, settings, device="cpu")
    assert bool(torch.isfinite(acc.forward_field).all())
