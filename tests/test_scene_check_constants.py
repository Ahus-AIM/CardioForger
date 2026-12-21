"""Constants and morphology that the scene checks reuse: the caches return what a fresh build
returns and never outlive the source they were made from; the card dilation of a ball is scipy's."""

import numpy as np
import pytest
import torch
from scipy import ndimage as ndi

from cardioforger.anatomy.accommodation import Lattice
from cardioforger.anatomy.device_constants import (
    cupy_view,
    device_constant,
    module_table,
)
from cardioforger.anatomy.layered_scene import Transform
from cardioforger.imaging.scene.anatomy_layered import binary_dilation_ball


class Owner:
    pass


def test_a_device_constant_is_made_once_for_the_same_source_and_again_for_another():
    owner, table = Owner(), np.array([1, 2, 3], np.int32)
    first = device_constant(owner, "table", table, "cpu")
    assert device_constant(owner, "table", table, "cpu") is first
    other = np.array([4, 5, 6], np.int32)  # the owner is given another object: a new copy
    second = device_constant(owner, "table", other, "cpu")
    assert second is not first and second.tolist() == [4, 5, 6]
    assert first.tolist() == [1, 2, 3]
    wide = device_constant(owner, "table", other, "cpu", torch.float64)  # dtype is part of the key
    assert wide.dtype == torch.float64 and second.dtype == torch.int32
    assert device_constant(Owner(), "table", table, "cpu") is not first  # owners do not share


def test_a_module_table_equals_the_tensor_it_replaces():
    table = np.array([3, 1, 4, 1, 5], np.int32)
    assert torch.equal(module_table("pi", table, "cpu"), torch.as_tensor(table))
    assert module_table("pi", table, "cpu") is module_table("pi", table, "cpu")


def test_the_pose_tensors_follow_the_pose_and_are_the_ones_a_fresh_build_gives():
    rng = np.random.default_rng(3)
    pose = Transform(
        matrix=np.eye(3) * 1.1 + 0.01 * rng.normal(size=(3, 3)),
        offset=rng.normal(size=3),
        pivot=rng.normal(size=3),
        rotation=np.eye(3),
        translation=rng.normal(size=3),
    )
    first = pose.tensors("cpu", torch.float64)
    assert pose.tensors("cpu", torch.float64) is first
    assert (
        pose.tensors("cpu", torch.float32)["m"].dtype == torch.float32
    )  # another dtype, another slot
    assert pose.tensors("cpu", torch.float64) is first
    for name, array in (("m", pose.matrix), ("o", pose.offset), ("pivot", pose.pivot)):
        assert torch.equal(first[name], torch.as_tensor(array, dtype=torch.float64))
    assert torch.equal(first["minv"], torch.as_tensor(np.linalg.inv(pose.matrix)))
    before = pose.to_chest(torch.ones(4, 3, dtype=torch.float64), "cpu")
    translation = float(first["tr"][0])
    pose.translation = pose.translation.copy()  # (on the host a tensor may share the array)
    pose.translation[0] += 5.0  # a pose changed in place is another pose
    moved = pose.tensors("cpu", torch.float64)
    assert moved is not first and float(moved["tr"][0]) == translation + 5.0
    assert not torch.equal(pose.to_chest(torch.ones(4, 3, dtype=torch.float64), "cpu"), before)


def test_a_lattice_grid_is_the_same_whether_its_constants_were_cached_or_not():
    lattice = Lattice((1.0, -2.0, 3.0), 0.5, (9, 8, 7))
    points = torch.tensor([[1.5, -1.0, 4.0], [2.0, 0.5, 5.5]], dtype=torch.float32)
    first = lattice.grid(points)
    again = lattice.grid(points)
    assert torch.equal(first, again)
    o = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)
    n = torch.tensor([9.0, 8.0, 7.0], dtype=torch.float64)
    q = (points.double() - o) / 0.5
    assert torch.equal(first, (2 * q / (n - 1) - 1)[:, [2, 1, 0]].float().reshape(1, 1, 1, -1, 3))
    other = Lattice((0.0, 0.0, 0.0), 1.0, (5, 5, 5))  # another lattice never reads this one's cache
    assert not torch.equal(other.grid(points), first)


@pytest.mark.parametrize("reach", [1, 2, 3])
def test_the_ball_dilation_on_the_device_is_scipys_voxel_for_voxel(reach):
    rng = np.random.default_rng(reach)
    axes = np.arange(-reach, reach + 1)
    ball = (axes[:, None, None] ** 2 + axes[None, :, None] ** 2 + axes[None, None, :] ** 2) <= (
        reach * reach
    )
    for shape, density in (
        ((17, 15, 13), 0.02),
        ((9, 9, 9), 0.3),
        ((2, 6, 7), 0.1),
        ((1, 1, 1), 1.0),
    ):
        mask = rng.random(shape) < density
        mask[0, 0, 0] = True  # the edge: nothing comes from beyond it
        mask[-1, -1, -1] = True
        expected = ndi.binary_dilation(mask, ball)
        got = binary_dilation_ball(torch.as_tensor(mask), reach).numpy()
        assert got.dtype == bool and (got == expected).all(), (shape, reach)
    assert not binary_dilation_ball(torch.zeros(5, 5, 5, dtype=torch.bool), reach).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a_cupy_view_of_a_static_buffer_is_made_once_and_follows_a_new_buffer():
    cupy = pytest.importorskip("cupy")
    owner = Owner()
    buffer = torch.arange(6, dtype=torch.float32, device="cuda:0")
    with cupy.cuda.Device(0):
        first = cupy_view(owner, "buffer", buffer)
        assert cupy_view(owner, "buffer", buffer) is first
        assert cupy.asnumpy(first).tolist() == list(range(6))
        buffer[0] = 7.0  # the view shares the memory: an in place change is seen
        assert float(cupy.asnumpy(first)[0]) == 7.0
        other = torch.zeros(3, device="cuda:0")
        second = cupy_view(owner, "buffer", other)
        assert second is not first and second.shape == (3,)
        assert cupy_view(Owner(), "buffer", buffer) is not first
