"""End-to-end renderer hooks preserve physical subvoxel leaflet signal."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_imaging_mr import BOUNDS, make_protocol, phantom

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.mr import signal
from cardioforger.imaging.renderers import MRRenderer
from cardioforger.imaging.scene.layer import Scene
from cardioforger.imaging.scene.shell_leaflets import PARTS, AcceptedShellLayer


def film_scene():
    surface = SimpleNamespace(
        name="aortic",
        vertices_m=np.array([[-0.1, -0.1, 0.0005], [0.1, -0.1, 0.0005], [0, 0.1, 0.0005]]),
        triangles=np.array([[0, 1, 2]], dtype=np.int64),
        triangle_thickness_m=np.array([0.00045]),
    )
    layer = object.__new__(AcceptedShellLayer)
    layer.reference = (surface,)
    layer.part_names = (PARTS["aortic"], "lumen:37")
    layer.material_role_overrides = {37: "blood"}
    layer.identity = "physical-film-renderer-fixture"
    layer.device = "cpu"
    layer._surfaces = lambda frame: (surface,)
    layer.metadata = lambda: {"name": layer.name, "identity": layer.identity}
    return Scene([layer])


def test_renderer_resolves_film_that_has_no_occupied_raster_voxels():
    parts, materials, frames = phantom([0.0, 0.0], "cpu")
    protocol = make_protocol(matrix=[1, 1], views_per_segment=1, phases=1, phase_duration_s=0.004)
    scene = film_scene()
    reference = MRRenderer(0.002, BOUNDS, seed=1)
    reference_prepared = reference.prepare(parts, materials, protocol, "cpu", scene=scene)
    reference_job = reference.start(reference_prepared, frames)
    raster = reference_job.raster(reference_prepared.cache, 0)
    assert not (raster.part_id == mesh_parts.part_ids()[PARTS["aortic"]]).any()
    categorical = reference.render(reference_prepared, frames)
    renderer = MRRenderer(0.002, BOUNDS, seed=1, leaflet_sampling="interval")
    prepared = renderer.prepare(parts, materials, protocol, "cpu", scene=scene)
    result = renderer.render(prepared, frames)
    role = materials.properties.roles["connective"]
    leaflet = signal.bssfp_steady_state(
        torch.tensor(role.pd_relative),
        torch.tensor(role.t1_ms),
        torch.tensor(role.t2_ms),
        protocol.tr_ms,
        protocol.te_ms,
        protocol.flip_deg,
    )
    fraction = 0.00045 / protocol.slice_thickness_m
    expected = categorical.cine * (1 - fraction) + leaflet * fraction
    torch.testing.assert_close(result.cine, expected, rtol=1e-6, atol=1e-8)
    assert not torch.equal(result.cine, categorical.cine)
    assert result.metadata()["leaflet_sampling"]["mode"] == "interval"
    assert result.metadata()["leaflet_sampling"]["per_frame"][0]["active_leaflet_rays"] == 1
    with pytest.raises(NotImplementedError, match="cannot silently omit interval"):
        renderer.prepare_tensor(prepared, frames)


def test_interval_renderer_full_field_uses_physical_chi_before_fft():
    parts, materials, frames = phantom([0.0, 0.0], "cpu")
    protocol = make_protocol(
        matrix=[1, 1],
        views_per_segment=1,
        phases=1,
        phase_duration_s=0.004,
        off_resonance={"offset_hz": 12.0},
        susceptibility={"role_ppm": {"connective": 0.4}, "coarse_factor": 2, "padding_factor": 2},
        excitation={"b1_scale": 0.9, "slice_profile": "cosine"},
    )
    renderer = MRRenderer(0.002, BOUNDS, seed=1, leaflet_sampling="interval")
    prepared = renderer.prepare(parts, materials, protocol, "cpu", scene=film_scene())
    job = renderer.start(prepared, frames)
    for index, slots in job.groups:
        job.frame_work(job.raster(prepared.cache, index), index, slots, prepared.cache)
    assert job.ext.susceptibility.values.abs().max() > 0
    assert job.ext.susceptibility.builds == 1
    result = job.finish(prepared.cache)
    assert torch.isfinite(result.kspace).all() and result.cine.max() > 0


def test_interval_quadrature_validation_fails_before_rendering():
    for options in (
        {"leaflet_sampling": "unknown"},
        {"leaflet_quadrature_order": 1},
        {"leaflet_transverse_order": 0},
    ):
        with pytest.raises(ValueError):
            MRRenderer(0.002, BOUNDS, seed=1, **options)
