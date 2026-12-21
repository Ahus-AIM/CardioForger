"""CT z-slab rasterisation/projection and float32 projection storage agree with the default.

Synthetic, small; the reference is the original single-raster float64 path.
"""

import dataclasses
import itertools
import json

import numpy as np
import pytest
import torch
from imaging_support import cube_mesh, devices, make_frame, make_parts
from test_imaging_ct import acquisition

from cardioforger.imaging.ct import projector
from cardioforger.imaging.materials import (
    CTMaterials,
    MaterialSet,
    RoleAssignment,
    default_config_path,
)
from cardioforger.imaging.renderers import CTRenderer
from cardioforger.imaging.volume import VoxelGrid


def _setup(device):
    points, cells, _ = cube_mesh(3, 0.024, origin=(-0.012, -0.012, -0.012))
    labels = np.array([30 + (k % 3) for k in range(len(cells))])
    parts, positions = make_parts(points, cells, labels, device=device)
    roles = RoleAssignment.from_dict(
        json.loads(default_config_path("roles_karlsruhe_default.json").read_text())
    )
    ct = CTMaterials.from_dict(
        json.loads(default_config_path("ct_materials_default.json").read_text())
    )
    parts = type(parts)(**{**parts.__dict__, "wall_band_m": roles.wall_bands_m()})
    frames = []
    for k in range(6):
        moved = positions.copy()
        moved[:, 2] += 0.004 * k / 5
        frames.append(make_frame(moved, 0.02 * k, tag=f"s{k}"))
    return parts, MaterialSet(roles, ct), frames


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("spectrum", ["mono", "poly"])
def test_slabs_and_float32_projections_match_the_single_raster(device, spectrum):
    parts, materials, frames = _setup(device)
    acq = acquisition(
        detector_rows=24,
        detector_cols=40,
        detector_pitch_m=(0.002, 0.002),
        projections=6,
        rotation_time_s=0.12,
    )
    if spectrum == "poly":
        acq = dataclasses.replace(acq, spectrum="poly", detector=acq.detector)
    bounds = ((-0.02, -0.02, -0.02), (0.02, 0.02, 0.02))
    reference = CTRenderer(0.001, bounds, seed=1)
    base = reference.render(reference.prepare(parts, materials, acq, device), frames)
    for slabs, dtype in ((1, "float32"), (4, "float64"), (4, "float32")):
        renderer = CTRenderer(0.001, bounds, seed=1, slabs=slabs, projection_dtype=dtype)
        result = renderer.render(renderer.prepare(parts, materials, acq, device), frames)
        li = result.line_integrals.double()
        assert (li - base.line_integrals).abs().max() < 1e-5 * base.line_integrals.abs().max()
        # The reference output is float32 (ulp 2.4e-4 HU at the 3000 HU of this phantom) and
        # its rays are float32 sums: summation-order changes move voxels by a few ulps.
        hu = (result.reconstruction_hu.double() - base.reconstruction_hu.double()).abs()
        assert float(hu.mean()) < 5e-4, (slabs, dtype, float(hu.mean()))
        assert float(hu.max()) < 5e-3, (slabs, dtype, float(hu.max()))
        assert result.metadata()["slab_projection"]["slabs"] == slabs


def test_slab_plan_covers_the_grid_with_overlap():
    parts, materials, frames = _setup("cpu")
    renderer = CTRenderer(0.001, ((-0.02,) * 3, (0.02,) * 3), seed=1, slabs=3)
    prepared = renderer.prepare(
        parts, materials, acquisition(projections=4, rotation_time_s=0.08), "cpu"
    )
    job = renderer.start(prepared, frames)
    plan = job.slab_plan
    assert len(plan) == 3 and plan[0][1][0] is None and plan[-1][1][1] is None
    grid = prepared.grid
    for (slab, (_, hi)), (nxt, _) in itertools.pairwise(plan):
        top = slab.origin_m[2] + slab.shape[2] * slab.spacing_m
        assert top > hi + slab.spacing_m and nxt.origin_m[2] < hi - slab.spacing_m
    assert plan[0][0].origin_m == grid.origin_m
    with pytest.raises(ValueError, match="shared pass"):
        job.raster(prepared.cache, 0)
    with pytest.raises(ValueError):
        CTRenderer(0.001, None, seed=1, slabs=0)


def test_projector_z_range_split_sums_to_the_whole():
    grid = VoxelGrid((-0.01, -0.01, -0.01), 0.001, (20, 20, 20))
    generator = torch.Generator().manual_seed(0)
    volume = torch.rand(20, 20, 20, generator=generator) * 20
    acq = acquisition(detector_rows=16, detector_cols=16, detector_pitch_m=(0.003, 0.003))
    whole = projector.project(volume, grid, acq, 0.4)
    split = 0.002
    parts = [
        projector.project(volume, grid, acq, 0.4, z_range_m=(None, split)),
        projector.project(volume, grid, acq, 0.4, z_range_m=(split, None)),
    ]
    assert torch.allclose(parts[0] + parts[1], whole, rtol=1e-6, atol=1e-9)


def test_slab_scene_counts_retain_nested_outlet_groups():
    from cardioforger.imaging.renderers import _add_scene_counts

    total = {}
    _add_scene_counts(total, {"fat": 12, "outlets": {"wall": 7, "blood": 4}})
    _add_scene_counts(total, {"fat": 5, "outlets": {"wall": 3, "blood": 9}})
    assert total == {"fat": 17, "outlets": {"wall": 10, "blood": 13}}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA CT projector integration")
@pytest.mark.parametrize("slabs", [1, 3])
@pytest.mark.parametrize("spectrum", ["mono", "poly"])
def test_native_projector_renderer_matches_reference(slabs, spectrum):
    parts, materials, frames = _setup("cuda:0")
    acq = dataclasses.replace(
        acquisition(
            detector_rows=16,
            detector_cols=24,
            detector_pitch_m=(0.003, 0.003),
            projections=6,
            rotation_time_s=0.12,
        ),
        spectrum=spectrum,
    )
    options = dict(spacing_m=0.002, bounds_m=((-0.02,) * 3, (0.02,) * 3), seed=1, slabs=slabs)
    reference = CTRenderer(**options)
    native = CTRenderer(**options, projector_backend="fused")
    expected = reference.render(reference.prepare(parts, materials, acq, "cuda:0"), frames)
    actual = native.render(native.prepare(parts, materials, acq, "cuda:0"), frames)
    assert torch.allclose(actual.line_integrals, expected.line_integrals, rtol=3e-6, atol=1e-7)
    assert (actual.reconstruction_hu - expected.reconstruction_hu).abs().mean() < 0.01
    assert actual.metadata()["projector_backend"] == "fused"


def test_reconstruction_crop_preserves_complete_projection_domain():
    parts, materials, frames = _setup("cpu")
    acq = acquisition(detector_rows=12, detector_cols=20, projections=6, rotation_time_s=0.12)
    bounds = ((-0.02,) * 3, (0.02,) * 3)
    base_renderer = CTRenderer(0.004, bounds, seed=1)
    base = base_renderer.render(base_renderer.prepare(parts, materials, acq, "cpu"), frames)
    cropped = CTRenderer(
        0.004,
        bounds,
        seed=1,
        reconstruction_bounds_m=((-0.012,) * 3, (0.012,) * 3),
        reconstruction_spacing_m=0.004,
    )
    prepared = cropped.prepare(parts, materials, acq, "cpu")
    result = cropped.render(prepared, frames)
    assert prepared.grid == base.grid
    assert result.grid.shape == (6, 6, 6)
    torch.testing.assert_close(result.projections, base.projections, rtol=0, atol=0)
    torch.testing.assert_close(
        result.reconstruction_hu, base.reconstruction_hu[2:8, 2:8, 2:8], rtol=1e-5, atol=1e-3
    )
    assert result.metadata()["attenuation_grid"]["shape"] == base.grid.shape
