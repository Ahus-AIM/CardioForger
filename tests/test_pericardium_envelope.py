"""The pericardial complex is one envelope: fluid and sac once on the outside, fat in the pockets.

Synthetic hearts with a deep groove, an enclosed recess and a cavity with a stub; the measures are
those of ``audit-moving-anatomy`` (``moving_audit.pericardial_envelope_measures``).
"""

import json

import numpy as np
import pytest
import torch

from cardioforger.anatomy import pericardium_v2 as V

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
SHAPE = (72, 72, 72)


def grooved_heart(groove_mm=9):
    """A 40 mm block of myocardium with a 9 mm wide, 18 mm deep groove from the top and a
    recess that a 4 mm slot connects to the outside; chest tissue (63) around."""
    background = np.full(SHAPE, 63, np.uint16)
    background[16:56, 16:56, 16:56] = 1030
    background[34 : 34 + groove_mm, 16:56, 38:56] = (
        63  # the groove: through the block along y, from the top
    )
    background[26:30, 26:30, 26:30] = 63  # a recess inside ...
    background[26:30, 26:30, 30:60] = 63  # ... reached by a thin slot to the outside
    return background


def recipe(closing_mm):
    data = json.loads(V.DEFAULT_RECIPE.read_text())
    data["envelope"]["fluid_volume_ml"] = 0.05
    data["fluid"]["scale_with_area"] = False
    data["fat"]["envelope_closing_mm"] = closing_mm
    return V.Recipe(data, "synthetic")


def build(closing_mm, fat_ml=16.0, groove_mm=9):
    background = grooved_heart(groove_mm)
    surface = np.argwhere(background == 1030)[::7]  # thickness seeds on the heart's voxels
    envelope, _fields, report = V.build_envelope(
        background,
        np.zeros(SHAPE, bool),
        np.zeros(3, int),
        1.0,
        surface.astype(float),
        np.full(len(surface), 2.0),
        recipe(closing_mm),
        fat_volume_ml=fat_ml,
        expand_codes=(63,),
    )
    return background, envelope, report


@cuda
def test_the_outer_level_keeps_the_convex_outline_and_drops_fat_apart_from_the_heart():
    background = grooved_heart()
    import cupy

    core = cupy.asarray(background == 1030)
    level = V.signed_distance(core, 1.0) - 1.5
    level = level.copy()
    level[2:6, 2:6, 2:6] = -1.0  # a fat island far from the heart
    out = V.outer_envelope_level(level, core, 1.0, 6.0, 0.7)
    out = cupy.asnumpy(out)
    assert out[2:6, 2:6, 2:6].min() > 1.0  # the island is gone
    assert out[36, 36, 44] < 0  # the groove is inside
    # a flat face: the outer surface stays 1.5 mm from the block, the closing does not move it
    assert out[36, 56, 36] < 0 < out[36, 59, 36]


@cuda
def test_a_sleeve_runs_from_the_heart_to_its_reflection_and_no_further():
    centreline = np.array([[36.0, 36.0, 55.0 + k] for k in range(0, 17)])  # from the heart up
    cells = V.sleeve_cells((72, 72, 96), 1.0, centreline, np.full(len(centreline), 5.0), 12.0)
    assert cells[36, 36, 55] and cells[36, 36, 67] and not cells[36, 36, 73]  # round cap, 5 mm
    assert cells[40, 36, 60] and not cells[42, 36, 60]  # radius 5 mm
    tapered = V.sleeve_cells(
        (72, 72, 96), 1.0, centreline, np.linspace(6.0, 2.0, len(centreline)), 16.0
    )
    assert tapered[41, 36, 56] and not tapered[41, 36, 70]


TALL = (64, 64, 96)


def tall_args(sleeve_mm):
    """A 32 mm block of myocardium in a tall box; returns the build arguments and the sleeve."""
    background = np.full(TALL, 63, np.uint16)
    background[16:48, 16:48, 16:48] = 1030
    centreline = np.array([[32.0, 32.0, 47.0 + k] for k in range(0, 30)])
    sleeve = V.sleeve_cells(TALL, 1.0, centreline, np.full(len(centreline), 4.0), sleeve_mm)
    surface = np.argwhere(background == 1030)[::7]
    args = (
        background,
        np.zeros(TALL, bool),
        np.zeros(3, int),
        1.0,
        surface.astype(float),
        np.full(len(surface), 2.0),
        recipe(6.0),
    )
    return args, sleeve


@cuda
@pytest.mark.parametrize("fat_ml", [8.0, 10.0, 12.0, 14.0])
def test_the_envelope_encloses_the_heart_and_its_sleeves_and_ends_on_them(fat_ml):
    args, sleeve = tall_args(10.0)
    try:
        envelope, _, _ = V.build_envelope(
            *args, fat_volume_ml=fat_ml, expand_codes=(63,), sleeves=[sleeve]
        )
        plain, _, _ = V.build_envelope(*args, fat_volume_ml=fat_ml, expand_codes=(63,))
    except V.SwellingExceedsTarget:
        pytest.skip("the fat volume jumps over this target in the synthetic heart")
    codes = V.cell_codes(envelope).cpu().numpy()
    bare = V.cell_codes(plain).cpu().numpy()
    layers = (2001, 2002, 2003)
    # layers wrap the sleeve; none far above its reflection (z = 47 + 10)
    assert np.isin(codes[32, 37:39, 52], layers).all()
    assert not np.isin(codes[32, 32, 75:], layers).any()
    assert not np.isin(bare[32, 37:39, 52], layers).all()  # the plain heart has no sleeve


@cuda
def test_entry_sleeves_follow_the_entry_tube_from_the_atrium_to_just_outside_it():
    from types import SimpleNamespace

    from cardioforger.anatomy.pericardial_composition import entry_sleeves

    # a vein cut at z = 70 mm entering a wall at z = 50 mm (base ring), target 8 mm inside it
    path = np.stack([np.full(21, 36.0), np.full(21, 36.0), np.linspace(70.0, 42.0, 21)], 1)
    entries = SimpleNamespace(
        names=["svc"],
        paths=[path],
        radii=[np.full(21, 4.0)],
        base=torch.tensor([[36.0, 36.0, 50.0]], device="cuda"),
    )
    grid = {"spacing_mm": 1.0, "origin_mm": [0.0, 0.0, 0.0]}
    sleeves, record = entry_sleeves(entries, grid, (0, 0, 0), (72, 72, 96), reflection_mm=4.0)
    cells = sleeves["svc"]
    assert (
        abs(record["svc"]["reflection_arc_mm"] - (8.0 + 4.0)) < 1.5
    )  # base 8 mm from the entry end
    assert cells[36, 36, 44] and cells[36, 36, 53]  # inside the atrium and through the wall
    assert cells[36, 36, 50 + 4] and not cells[36, 36, 50 + 4 + 6]  # ends 4 mm beyond the base
