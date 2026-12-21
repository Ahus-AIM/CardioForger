"""A grid reused across frames paints exactly what a fresh grid does (frame 0, then frame 1)."""

from types import SimpleNamespace

import torch

from cardioforger.imaging.scene.anatomy import AnatomyLayer

SHAPE = (24, 4, 4)


class _Grid:
    """Hashable like ``VoxelGrid`` (frozen dataclass): equal grids compare equal."""

    shape = SHAPE

    def __eq__(self, other):
        return isinstance(other, _Grid)

    def __hash__(self):
        return 1

    def world_centres(self, device):
        axes = [torch.arange(n, dtype=torch.float64) + 0.5 for n in self.shape]
        return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)


def _owners(points, frame):
    """An owner per point that depends on the frame in two places: the motion's support box
    (x in 0..6) and a vessel region outside it (x in 12..16)."""
    x = points[:, 0]
    out = torch.zeros(len(points), dtype=torch.int32)
    out[(x < 6)] = 100 + frame
    out[(x > 12) & (x < 16)] = 200 + frame
    return out


class _Layer(AnatomyLayer):
    motion = property(lambda self: self._motion)

    def __init__(self, widen):
        self.device, self.widen = "cpu", widen
        self._motion = SimpleNamespace(
            _key=lambda positions: ("frame", positions),
            current_support=lambda points, positions: points[:, 0] < 6,
        )
        self._frame_owners = self._grid_owners = self._previous_grid = None

    def _frame_positions(self, frame):
        return frame

    def _query(self, points, *, heart=False, strict=True, positions=None):
        return _owners(points, 0 if positions is None else positions)

    def _support_owner(self, grid, points, index, positions):
        return _owners(points[index], positions)

    def _current_support(self, grid, points, positions):
        support = super()._current_support(grid, points, positions)
        if self.widen:  # the vessel region of the frame
            support = support | ((points[:, 0] > 12) & (points[:, 0] < 16))
        return support


def _paint_second_frame(layer):
    grid = _Grid()
    layer._grid_state(grid, 5)  # a first frame on the grid, so the second takes the reused path
    return layer._grid_state(grid, 6)["owner"]


def test_a_reused_grid_equals_a_fresh_one_when_the_support_covers_every_frame_dependent_place():
    fresh = _Layer(widen=False)._grid_state(_Grid(), 6)["owner"]  # the full query
    assert _paint_second_frame(_Layer(widen=True)).equal(fresh)


def test_a_support_that_leaves_a_frame_dependent_place_out_gives_a_different_reused_grid():
    fresh = _Layer(widen=False)._grid_state(_Grid(), 6)["owner"]
    reused = _paint_second_frame(_Layer(widen=False))
    assert not reused.equal(fresh)  # what the layer did before it widened its support
    assert int((reused != fresh).sum()) > 0
