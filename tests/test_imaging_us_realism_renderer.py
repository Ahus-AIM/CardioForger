"""Actual tiny forward renders exercise source clocks and shared propagation input.

The CPU forward operator and exact tetrahedral interval union remain real; only
recording wrappers observe their inputs/outputs. No native image/clinical claim.
"""

from dataclasses import replace

import numpy as np
import pytest
import torch
from imaging_support import make_frame
from test_imaging_us import roles_and_materials, us_mesh, us_parts
from test_imaging_us_motion import protocol

from cardioforger.imaging.materials import MaterialSet
from cardioforger.imaging.scene.layer import PericardiumLayer, Scene
from cardioforger.imaging.us import renderer as renderer_module
from cardioforger.imaging.us.protocol import USProbe, USSurfaces
from cardioforger.imaging.us.realism import USRealism
from cardioforger.imaging.us.renderer import USRenderer


def _tiny_case(mode, *, end_s=0.004, propagation=True):
    points, cells, labels, faces = us_mesh()
    points = points * 0.5
    assignment, materials = roles_and_materials()
    parts = us_parts(points, cells, labels, faces, assignment.wall_bands_m())
    velocity = np.array([0.01, 0.0, 0.02])
    clocks = np.array([0.0, 0.002, end_s])
    frames = [make_frame(points + velocity * t, t) for t in clocks]
    shell = PericardiumLayer.build(parts, points)

    def shadow(points, origin, time_s, frequency_hz, *args, output_dtype=torch.float64, **kwargs):
        value = 0.5 if frequency_hz == 1.25e6 else 0.25
        return torch.full((len(points),), value, dtype=output_dtype, device=points.device)

    shell.shadowing = shadow
    shell.shadowing_float32 = lambda *args, **kwargs: shadow(
        *args, output_dtype=torch.float32, **kwargs
    )
    shell.attenuations_from_materials = lambda material: {"synthetic_constant": 0.0}
    scene = Scene([shell])
    strength = 1.0 if propagation else 0.0
    settings = USRealism(
        temporal_mode=mode,
        physical_transmit=strength,
        myocardial_delay=strength,
        receive_shadow=strength,
        pressure_boundary=1,
        path_backend="tetrahedral",
    )
    p = protocol(
        elements=2,
        transmits=3,
        lines=3,
        samples_axial=8,
        frames=2,
        start_time_s=0.0005,
        frame_interval_s=0.001,
        motion_sampling="linear_saved_state",
        scatterers_per_mm3=0.00003,
        blood_scatterers_per_mm3=0.001,
        depth_m=0.1,
        sampling_rate_hz=20e6,
        elevation_profile="uniform",
        pixels_per_mm=0.1,
        probe=USProbe((0.02, 0.02, -0.005), (0, 0, 1), (1, 0, 0)),
        attenuation_model="power_law",
        spectrum_support="full",
        myocardial_backscatter_power=3.9,
        surfaces=USSurfaces(enabled=True, density_per_mm2=0.002),
        realism=settings,
    )
    render = USRenderer(17, deposit="torch")
    prepared = render.prepare(parts, MaterialSet(assignment, materials), p, "cpu", frames[0], scene)
    assert prepared.scene["tissue"].count > 0 and prepared.scene["surfaces"].count > 0
    return render, prepared, frames, points, velocity


@pytest.mark.parametrize("mode,formations", [("per_transmit", 6), ("frame_snapshot", 2)])
def test_real_forward_geometry_clock_and_complete_shared_source(monkeypatch, mode, formations):
    render, prepared, frames, points, velocity = _tiny_case(mode)
    records = []
    original = renderer_module.propagation_operator

    def observe(prepared_arg, vertices, time_s, **kwargs):
        # This is the actual source factory, exact tetrahedral paths, and complete
        # Fourier forward calculation. The wrapper never substitutes RF.
        assert prepared_arg is prepared
        expected = torch.as_tensor(points + velocity * time_s, dtype=torch.float64)
        torch.testing.assert_close(vertices, expected, rtol=0, atol=8 * np.finfo(np.float64).eps)
        operator = original(prepared_arg, vertices, time_s, **kwargs)
        assert operator.delay_provider.backend == "tetrahedral"
        frame_prepare = operator.prepare_frame

        def observe_frame(q, amplitude, **source):
            mask = source["myocardial_mask"]
            payload = source["pressure_boundary"]
            pre = source["pre_shadow_amplitude"]
            pre_payload = source["pre_shadow_pressure"]
            payload.validate(q)
            pre_payload.validate(q)
            assert len(q) == len(amplitude) == len(pre) == len(mask)
            assert mask.dtype == torch.bool and mask.any()
            assert not mask[payload.source_start :].any()
            assert not amplitude[payload.source_start :][
                prepared.scene["surfaces"].normal_orientation != 0
            ].any()
            assert torch.equal(amplitude, pre * 0.25)
            assert torch.equal(payload.coefficient_vectors, pre_payload.coefficient_vectors * 0.25)
            frame = frame_prepare(q, amplitude, **source)
            assert (
                frame.FMC is not None and frame.formation["backend"] == "continuous CPU reference"
            )
            assert torch.isfinite(frame.FMC).all()
            # Nonzero myocardial one-way delay is from actual moved native tets,
            # not a random screen. Exact interval union is exercised by form().
            delays = operator.delay_provider(q, prepared.engine.element_x)
            assert torch.isfinite(delays).all() and delays.abs().max() > 0
            records.append((float(time_s), q.clone(), frame))
            return frame

        operator.prepare_frame = observe_frame
        return operator

    monkeypatch.setattr(renderer_module, "propagation_operator", observe)
    result = render.render(prepared, frames)
    assert torch.isfinite(result.bmode).all() and torch.isfinite(result.envelope).all()
    assert result.envelope.abs().max() > 0
    assert len(records) == formations
    actual = result.transmit_times_s
    pri = prepared.protocol.pulse_repetition_interval_s
    np.testing.assert_allclose(
        actual, result.frame_times_s[:, None] + pri * np.arange(3), rtol=0, atol=1e-15
    )
    geometry = np.array(result.metadata()["frames"]["source_geometry_times_s"])
    if mode == "frame_snapshot":
        np.testing.assert_array_equal(
            geometry, np.broadcast_to(result.frame_times_s[:, None], actual.shape)
        )
        np.testing.assert_array_equal([x[0] for x in records], result.frame_times_s)
        assert np.all(actual[:, -1] > geometry[:, -1])
    else:
        np.testing.assert_array_equal(geometry, actual)
        np.testing.assert_array_equal([x[0] for x in records], actual.ravel())
        assert not torch.equal(records[0][1], records[1][1])
    assert len(result.metadata()["propagation"]["evaluations"]) == formations


def test_snapshot_still_rejects_uncovered_actual_last_listen():
    render, prepared, frames, _, _ = _tiny_case("frame_snapshot", end_s=0.002)
    # Both geometry snapshots are within the source, but acquisition+listen of
    # the second frame extends beyond it. Snapshot is not temporal extrapolation.
    prepared.protocol = replace(prepared.protocol, start_time_s=0.0017, frame_interval_s=0.00005)
    with pytest.raises(ValueError, match="bracket"):
        render.render(prepared, frames[:2])


def test_snapshot_motion_reuse_preserves_full_frames_and_source_metadata(monkeypatch):
    renderer, prepared, frames, _, _ = _tiny_case("frame_snapshot")
    monkeypatch.setenv("CARDIAC_US_REUSE_SNAPSHOT_MOTION", "0")
    reference = renderer.render(prepared, frames)
    monkeypatch.delenv("CARDIAC_US_REUSE_SNAPSHOT_MOTION")
    actual = renderer.render(prepared, frames)
    assert torch.equal(reference.bmode, actual.bmode)
    assert torch.equal(reference.envelope, actual.envelope)
    assert actual.metadata()["execution"]["snapshot_source_state_reuse"]
    assert (
        reference.metadata()["frames"]["source_geometry_times_s"]
        == actual.metadata()["frames"]["source_geometry_times_s"]
    )
