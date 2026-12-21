"""The exact Euclidean distance transforms of the heart build on CUDA equal scipy in every voxel.

scipy's ``distance_transform_edt`` and the slab implementation of the banded signed distance are
the reference operators; the CUDA tests skip by name without a card. The CPU path is tested
everywhere.
"""

import numpy as np
import pytest
import torch
from scipy import ndimage

from cardioforger.components.ct_mesh import coronary_graph as G
from cardioforger.components.ct_mesh import edt_cuda as E

needs_cuda = pytest.mark.skipif(not E.cuda_available(), reason="CUDA device required")

SPACINGS = [0.3, (0.3, 0.5, 0.7), 1.0, (0.3, 0.3, 0.45), 0.7, 0.15]


def _reference_banded(solid, h, limit, slab=48):
    """The scipy slab implementation of ``SolidField`` (reference operator, kept verbatim)."""
    halo = int(np.ceil(limit / h)) + 1
    n = len(solid)
    sd = np.empty(solid.shape, np.float32)
    for k in range(0, n, slab):
        stop = min(k + slab, n)
        lo, hi = max(k - halo, 0), min(stop + halo, n)
        part, core = solid[lo:hi], slice(k - lo, stop - lo)
        out = (
            ndimage.distance_transform_edt(~part, sampling=h)[core]
            if part.any()
            else np.full(part[core].shape, limit)
        )
        ins = (
            ndimage.distance_transform_edt(part, sampling=h)[core]
            if not part.all()
            else np.full(part[core].shape, limit)
        )
        out, ins = np.minimum(out, limit), np.minimum(ins, limit)
        sd[k:stop] = np.where(solid[k:stop], -ins + 0.5 * h, out - 0.5 * h)
    return sd


def _random_masks(seed, count):
    """Masks of random shape, density and structure; many have equally near features, the case
    in which scipy's choice among them decides the last bit of the distance."""
    rng = np.random.default_rng(seed)
    for trial in range(count):
        shape = tuple(int(x) for x in rng.integers(4, 40, 3))
        density = [0.0005, 0.002, 0.01, 0.05, 0.2, 0.5, 0.9][trial % 7]
        mask = rng.random(shape) < density
        if trial % 11 == 0:
            mask = ndimage.binary_dilation(mask, iterations=int(rng.integers(1, 4)))
        yield trial, ~mask if trial % 2 else mask


@needs_cuda
@pytest.mark.parametrize("spacing", SPACINGS, ids=str)
def test_the_distance_transform_equals_scipy_in_every_voxel_on_tie_rich_masks(spacing):
    voxels = 0
    for trial, mask in _random_masks(7, 70):
        if mask.all():
            continue
        want = ndimage.distance_transform_edt(mask, sampling=spacing)
        got = E.distance_transform_edt(mask, spacing, device="cuda")
        assert got.dtype == want.dtype == np.float64
        assert np.array_equal(got, want), (trial, mask.shape, int((got != want).sum()))
        limit = 0.5 + 0.37 * trial % 4
        assert np.array_equal(
            E.distance_transform_edt(mask, spacing, limit=limit, device="cuda"),
            np.minimum(want, limit),
        )
        voxels += want.size
    assert voxels > 200_000


@needs_cuda
def test_the_distance_transform_equals_scipy_for_features_at_the_grid_edge():
    cases = {}
    for name, index in {
        "corner": (0, 0, 0),
        "far corner": (-1, -1, -1),
        "edge": (0, -1, 5),
    }.items():
        mask = np.ones((13, 11, 17), bool)
        mask[index] = False
        cases[name] = mask
    face = np.ones((13, 11, 17), bool)
    face[0] = False  # a whole face is background
    cases["face"] = face
    lines = np.ones((13, 11, 17), bool)
    lines[:, 0, 0] = False
    lines[12, :, 16] = False
    cases["lines on the edges"] = lines
    thin = np.ones((1, 9, 9), bool)  # a single plane
    thin[0, 4, 4] = False
    cases["single plane"] = thin
    for name, mask in cases.items():
        for spacing in (0.3, (0.3, 0.5, 0.7)):
            want = ndimage.distance_transform_edt(mask, sampling=spacing)
            got = E.distance_transform_edt(mask, spacing, device="cuda")
            assert np.array_equal(got, want), name


@needs_cuda
def test_a_mask_without_background_takes_the_scipy_path():
    mask = np.ones((6, 7, 8), bool)
    E.usage(reset=True)
    got = E.distance_transform_edt(mask, 0.3, device="cuda")
    assert np.array_equal(got, ndimage.distance_transform_edt(mask, sampling=0.3))
    assert E.usage()["cuda_calls"] == 0


def _banded_cases():
    rng = np.random.default_rng(3)
    solid = np.zeros((40, 17, 15), bool)
    solid[8:14, 3:9, 4:10] = True
    solid[25:33, 9:15, 2:6] = True
    solid |= rng.random(solid.shape) > 0.995
    yield "blocks", solid, 0.5, 3.0
    yield "touching the grid edge", np.pad(solid[10:30], ((2, 0), (0, 0), (0, 0))), 0.3, 2.0
    one = np.zeros((70, 9, 9), bool)
    one[3, 4, 4] = True  # empty slabs and halos far from the only voxel
    yield "one voxel", one, 0.3, 1.5
    full = np.ones((70, 9, 9), bool)
    full[35:37, 2:5, 2:5] = False  # full slabs
    yield "full slabs", full, 0.3, 1.5
    yield "empty", np.zeros((20, 6, 7), bool), 0.3, 1.5
    yield "solid", np.ones((20, 6, 7), bool), 0.3, 1.5
    wide = rng.random((60, 12, 12)) > 0.99
    yield "scattered", wide, 0.3, 3.0


@needs_cuda
@pytest.mark.parametrize("name,solid,h,limit", list(_banded_cases()), ids=lambda v: str(v)[:24])
def test_the_banded_signed_distance_equals_the_scipy_slabs_in_every_voxel(name, solid, h, limit):
    want = _reference_banded(solid, h, limit)
    for slab in (48, 7):
        got = E.banded_signed_distance(solid, h, limit, device="cuda", slab=slab)
        assert got.dtype == want.dtype == np.float32
        assert np.array_equal(got, want), (name, slab)
    assert np.array_equal(G._banded_signed_distance(solid, h, limit, device="cuda"), want)


def test_the_banded_signed_distance_on_the_scipy_path_is_the_reference():
    for name, solid, h, limit in _banded_cases():
        want = _reference_banded(solid, h, limit)
        assert np.array_equal(E.banded_signed_distance(solid, h, limit, device="cpu"), want), name


def test_the_cpu_path_equals_scipy_and_counts_as_scipy(monkeypatch):
    mask = next(m for _, m in _random_masks(1, 3) if not m.all())
    E.usage(reset=True)
    got = E.distance_transform_edt(mask, (0.3, 0.5, 0.7), limit=1.2, device="cpu")
    want = np.minimum(ndimage.distance_transform_edt(mask, sampling=(0.3, 0.5, 0.7)), 1.2)
    assert np.array_equal(got, want)
    used = E.usage(reset=True)
    assert used["scipy_calls"] == 1 and used["cuda_calls"] == 0 and used["device"] == "scipy"


def test_a_machine_without_a_card_runs_scipy_whatever_device_is_named(monkeypatch):
    monkeypatch.setattr(E, "cuda_available", lambda: False)
    mask = next(m for _, m in _random_masks(2, 3) if not m.all())
    for named in (None, "cuda", "cuda:0"):
        E.usage(reset=True)
        got = E.distance_transform_edt(mask, 0.3, device=named)
        assert np.array_equal(got, ndimage.distance_transform_edt(mask, sampling=0.3))
        assert E.usage()["cuda_calls"] == 0
    monkeypatch.setenv(E.DEVICE_VARIABLE, "cuda:0")
    assert E.default_device() is None


def test_the_default_device_follows_the_environment(monkeypatch):
    monkeypatch.setattr(E, "cuda_available", lambda: True)
    monkeypatch.delenv(E.DEVICE_VARIABLE, raising=False)
    assert E.default_device() == "cuda"
    monkeypatch.setenv(E.DEVICE_VARIABLE, "auto")
    assert E.default_device() == "cuda"
    monkeypatch.setenv(E.DEVICE_VARIABLE, "cuda:1")
    assert E.default_device() == "cuda:1"
    monkeypatch.setenv(E.DEVICE_VARIABLE, "cpu")
    assert E.default_device() is None


@needs_cuda
def test_the_card_memory_of_a_call_is_bounded_by_the_offsets_and_the_slab(monkeypatch):
    """Six bytes per voxel (the int16 offsets and the bool features of the two transforms) and
    work arrays of at most 100 bytes per slab element for each of the two transforms."""
    monkeypatch.setattr(E, "SLAB_ELEMENTS", 1 << 16)
    solid = np.zeros((96, 80, 72), bool)
    solid[30:50, 20:40, 20:40] = True
    # earlier tests of the process may leave the cuBLAS workspace (about 8 MB) allocated
    held = torch.cuda.memory_allocated()
    E.usage(reset=True)
    got = E.banded_signed_distance(solid, 0.3, 3.0, device="cuda")
    peak = E.usage(reset=True)["peak_allocated_gb"] * 1e9
    assert np.array_equal(got, _reference_banded(solid, 0.3, 3.0))
    assert 0 < peak < 6 * solid.size + 2 * 100 * E.SLAB_ELEMENTS
    assert torch.cuda.memory_allocated() - held < 1e6  # everything of the call is released


@needs_cuda
def test_full_fit_fields_equal_scipy_even_on_uniform_masks():
    from cardioforger.components.ct_mesh import morph_target as target

    for _, mask in _random_masks(441, 15):
        got = target._fit_distance(mask, 0.7, "cuda:0", True)
        np.testing.assert_array_equal(got.view("u4"), target.signed_distance(mask, 0.7).view("u4"))
