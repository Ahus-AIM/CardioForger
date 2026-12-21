"""The echo-view renderer draws from the merged scene: the mesh cut stays inside the scene's own
regions (no second aortic wall), fills a region it does not cover (no gap) and a fan pixel that the
scene does not cover is a named error (synthetic volume and mesh, CPU)."""

from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.components import echo_view_mesh as em
from cardioforger.components import echo_view_planes as ev
from tests.echo_view_volume import Volume

SPACING = 0.002
PIXEL = 0.002
WALL, LUMEN, MYOCARDIUM = 40, 2830, 31
PARTS = {
    str(WALL): {"name": "heart:aortic_root_wall", "role": "vessel_wall"},
    str(LUMEN): {"name": "tube:aorta lumen", "role": "blood"},
    str(MYOCARDIUM): {"name": "heart:LV", "role": None},
    "2001": {"name": "fat", "role": "fat"},
    "2401": {"name": "scene:coronary_lumen", "role": "blood"},
    "2402": {"name": "scene:coronary_wall", "role": "vessel_wall"},
}


def _volume(left, right):
    """x < 0 holds part ``left``, x >= 0 part ``right`` (0 for no tissue)."""
    shape = (60, 20, 60)
    grid = np.zeros((1, *shape), np.uint16)
    grid[0, :30] = left
    grid[0, 30:] = right
    return Volume(grid, (-0.06, -0.02, -0.01), SPACING, [0.0], PARTS)


def _mesh(label, aside=None):
    """One tetrahedron of ``label`` that holds the whole fan region of the plane y = 0, and
    optionally one of the label ``aside`` that lies off the plane (a hole of the mesh there)."""
    nodes = np.array(
        [[-0.3, -0.1, -0.1], [0.3, -0.1, -0.1], [0.0, 0.2, -0.1], [0.0, -0.1, 0.5]], float
    )
    cells, labels = [[0, 1, 2, 3]], [label]
    if aside is not None:
        nodes = np.concatenate([nodes, nodes + np.array([0.0, 1.0, 0.0])])
        cells.append([4, 5, 6, 7])
        labels.append(aside)
    empty = np.zeros((0, 3), int)
    return SimpleNamespace(
        cells=np.array(cells),
        labels=np.array(labels),
        cavity={chamber: empty for chamber in ev.CHAMBERS},
        frame=lambda stamp: (nodes, []),
    )


def _view(vol, mesh):
    probe = ev.Probe(np.zeros(3), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), 0.10, 60.0, 0.02)
    x = (np.arange(50) - 24.5) * PIXEL
    z = 0.02 + (np.arange(36) + 0.5) * PIXEL
    X, Z = np.meshgrid(x, z)
    used = set()
    picture = em.draw_frame(mesh, vol, probe, X, Z, PIXEL, 0, used, view="synthetic")
    fan = probe.fan_mask(X, Z)
    return picture, used, X, fan


def _is(picture, name):
    colour = np.array(em._hex(ev.CLASS_COLOURS[name]), np.uint8)
    return (picture == colour).all(-1)


def test_the_mesh_does_not_draw_a_label_where_the_scene_holds_none_of_it():
    """The raster holds the root wall (40) on the left and the tube lumen on the right, while the
    mesh holds label 40 everywhere: the right half shows the lumen, never a second wall."""
    picture, used, X, fan = _view(_volume(WALL, LUMEN), _mesh(WALL))
    right = fan & (X > 3 * SPACING)
    left = fan & (X < -3 * SPACING)
    assert right.sum() > 100 and left.sum() > 100
    assert _is(picture, "blood in vessels")[right].all()
    assert not _is(picture, "vessel wall")[right].any()
    assert _is(picture, "vessel wall")[left].all()
    assert {"vessel wall", "blood in vessels"} <= used


def test_a_region_of_the_scene_that_the_mesh_does_not_cover_is_filled_not_left_open():
    """The raster holds myocardium (31) on the left but the only mesh tetrahedron is of another
    label: the interior of that region is not left as the neighbor's class (a gap)."""
    picture, _, X, fan = _view(_volume(MYOCARDIUM, LUMEN), _mesh(WALL, aside=MYOCARDIUM))
    inside = fan & (X < -3 * SPACING)
    assert _is(picture, "ventricular myocardium")[inside].all()


def test_a_fan_pixel_the_scene_does_not_cover_is_a_named_error():
    with pytest.raises(em.UncoveredVoxels, match="part 0"):
        _view(_volume(0, LUMEN), _mesh(WALL))


def test_the_coronary_bed_of_the_scene_is_drawn_where_the_mesh_holds_no_fat():
    """The raster holds fat (2001) only in a thin strip (the model's bed), the mesh holds no fat
    there: the strip shows as epicardial fat, also where it is too thin for the interior fill."""
    shape = (60, 20, 60)
    grid = np.full((1, *shape), LUMEN, np.uint16)
    grid[0, 28:32] = 2001  # a strip of four voxels
    vol = Volume(grid, (-0.06, -0.02, -0.01), SPACING, [0.0], PARTS)
    picture, used, X, fan = _view(vol, _mesh(WALL))
    inside = fan & (np.abs(X) < SPACING)  # the strip spans x = -2 .. +2 voxels
    assert inside.sum() > 10
    assert _is(picture, "epicardial fat")[inside].all()
    assert "epicardial fat" in used


def test_a_scene_vessel_in_fat_is_never_overdrawn_by_the_mesh_fat_or_the_bed():
    """A coronary (lumen of two voxels, a wall voxel on each side) runs through the scene's fat
    while the mesh holds fat on the whole plane: the lumen and the wall show as vessel, not fat."""
    shape = (60, 20, 60)
    grid = np.full((1, *shape), 2001, np.uint16)
    grid[0, 28:30] = 2402
    grid[0, 30:32] = 2401
    grid[0, 32:34] = 2402
    vol = Volume(grid, (-0.06, -0.02, -0.01), SPACING, [0.0], PARTS)
    picture, used, X, fan = _view(vol, _mesh(2001))
    lumen = fan & (X > 0.0) & (X < 2 * SPACING)  # the lumen spans x = 0 .. 2 voxels
    far = fan & (np.abs(X) > 8 * SPACING)
    assert lumen.sum() > 10 and far.sum() > 100
    assert _is(picture, "epicardial fat")[far].all()
    assert _is(picture, "blood in vessels")[lumen].all()
    assert not _is(picture, "epicardial fat")[
        fan & (X > -2 * SPACING + 1e-9) & (X < 4 * SPACING)
    ].any()
    assert {"blood in vessels", "vessel wall"} <= used
