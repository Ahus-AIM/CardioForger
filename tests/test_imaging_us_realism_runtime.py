"""Source runtime identity, scene isolation and saved vector composition."""

from types import SimpleNamespace as NS

import torch

from cardioforger.imaging.scene.layer import LayerInterface
from cardioforger.imaging.us.motion import SavedEchoStates
from cardioforger.imaging.us.protocol import USSurfaces
from cardioforger.imaging.us.realism import USRealism
from cardioforger.imaging.us.realism_scene_runtime import (
    SceneSourceRuntime,
    prepare_scene,
    surface_settings,
)


def test_scene_preparation_isolates_outer_control_between_protocols():
    layer = NS(name="pericardium", us_outer_layer_strength=0)
    scene = NS(layers=(layer,))
    reference = NS(realism=USRealism())
    candidate = NS(realism=USRealism(pericardial_outer_layer=1))
    assert prepare_scene(scene, reference) is scene
    changed = prepare_scene(scene, candidate)
    assert changed is not scene and changed.layers[0] is not layer
    assert changed.layers[0].us_outer_layer_strength == 1
    assert layer.us_outer_layer_strength == 0
    restored = prepare_scene(changed, reference)
    assert restored.layers[0].us_outer_layer_strength == 0
    assert changed.layers[0].us_outer_layer_strength == 1


def test_layered_scene_takes_both_pericardial_controls_from_the_protocol_including_zero():
    # a layered layer holds the USRealism defaults until a protocol is applied
    layer = NS(name="chest", anatomy_identity="test", _interfaces=["frozen packets"])
    scene = NS(layers=(layer,))
    unset = NS(realism=USRealism())
    assert (unset.realism.pericardial_outer_layer, unset.realism.pericardial_inner_layers) == (0, 1)
    assert prepare_scene(scene, unset) is scene  # an unset control is the realism default
    full = prepare_scene(scene, NS(realism=USRealism(pericardial_outer_layer=1)))
    assert full.layers[0].us_outer_layer_strength == 1
    assert full.layers[0].us_inner_layer_strength == 1
    assert full.layers[0]._interfaces is None and layer._interfaces == ["frozen packets"]
    # exactly 0 is applied, not ignored, on a layer that currently holds 1
    off = prepare_scene(full, NS(realism=USRealism(pericardial_outer_layer=0)))
    assert off is not full and off.layers[0].us_outer_layer_strength == 0
    assert full.layers[0].us_outer_layer_strength == 1
    scaled = prepare_scene(
        scene, NS(realism=USRealism(pericardial_outer_layer=0.1, pericardial_inner_layers=0.8))
    )
    assert (scaled.layers[0].us_outer_layer_strength, scaled.layers[0].us_inner_layer_strength) == (
        0.1,
        0.8,
    )
    assert prepare_scene(scaled, NS(realism=scaled_realism(0.1, 0.8))) is scaled


def scaled_realism(outer, inner):
    return USRealism(pericardial_outer_layer=outer, pericardial_inner_layers=inner)


def test_scene_preparation_keeps_coronary_motion_on_local_anatomy():
    from cardioforger.imaging.scene.coronary_tree import CoronaryTreeLayer

    anatomy = NS(name="chest", anatomy_identity="test", us_outer_layer_strength=0)
    coronary = CoronaryTreeLayer.__new__(CoronaryTreeLayer)
    coronary.anatomy = anatomy
    coronary._recent_controls = {0: "original cached geometry"}
    scene = NS(layers=(coronary, anatomy))
    protocol = NS(realism=USRealism(pericardial_outer_layer=1))

    prepared = prepare_scene(scene, protocol)
    local_coronary, local_anatomy = prepared.layers
    assert local_anatomy is not anatomy and local_coronary is not coronary
    assert local_coronary.anatomy is local_anatomy
    assert not hasattr(local_coronary, "_recent_controls")
    assert coronary.anatomy is anatomy and coronary._recent_controls


def test_pressure_material_binding_and_zero_settings_identity():
    surfaces = USSurfaces(enabled=True)
    reference = NS(surfaces=surfaces, realism=USRealism(), harmonic=1)
    assert surface_settings(reference) is surfaces
    candidate = NS(surfaces=surfaces, realism=USRealism(pressure_boundary=1), harmonic=1)
    assert surface_settings(candidate).reflection_polarity == "signed_chief_ray"
    assert surfaces.reflection_polarity == "magnitude"


def test_saved_pressure_vectors_share_shadow_rotation_without_normalization():
    rotation = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float64
    )
    vectors = torch.tensor([[0.0, 0.0, -2.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    shadow = torch.tensor([0.1, 0.2, 0.25, 0.5])
    final = SceneSourceRuntime.probe_vectors(vectors, shadow, rotation)
    unshadowed = SceneSourceRuntime.probe_vectors(vectors, None, rotation)
    assert torch.equal(final, torch.tensor([[-0.5, 0.0, 0.0], [0.0, 0.0, -0.5]]))
    assert torch.equal(unshadowed, torch.tensor([[-2.0, 0.0, 0.0], [0.0, 0.0, -1.0]]))
    # Source-frame interpolation acts on vector coefficients, not unit normals.
    states = SavedEchoStates(
        lambda i: {
            "pressure_vectors": final * (1 + i),
            "pressure_vectors_pre_shadow": unshadowed * (1 + i),
        }
    )
    sampled = states.sample(0, 1, 0.5)
    assert torch.equal(sampled["pressure_vectors"], final * 1.5)
    assert torch.equal(sampled["pressure_vectors_pre_shadow"], unshadowed * 1.5)
    assert torch.equal(
        SceneSourceRuntime.probe_vectors(torch.empty((0, 3)), shadow, rotation), torch.empty((0, 3))
    )


def test_interface_scale_contract_rejects_nonphysical_values():
    import pytest

    for bad in [-1, float("inf"), float("nan")]:
        with pytest.raises(ValueError, match="amplitude_scale"):
            LayerInterface(
                "plane",
                torch.empty((0, 3)),
                torch.empty((0, 3), dtype=torch.int64),
                "a",
                "b",
                amplitude_scale=bad,
            )


def test_eight_moving_frames_apply_actual_outer_surface_and_pressure_with_dynamic_blood():
    import numpy as np
    from imaging_support import make_frame
    from test_imaging_us import roles_and_materials, us_mesh, us_parts
    from test_imaging_us_motion import protocol

    from cardioforger.imaging.materials import MaterialSet
    from cardioforger.imaging.scene.layer import PericardiumLayer, Scene
    from cardioforger.imaging.scene.texture import TextureLayer
    from cardioforger.imaging.us.renderer import USRenderer

    points, cells, labels, faces = us_mesh()
    assignment, materials = roles_and_materials()
    parts = us_parts(points, cells, labels, faces, assignment.wall_bands_m())
    frames = [
        make_frame(points + np.array([0.0001 * np.sin(i), 0.0, 0.0]), i * 0.002) for i in range(10)
    ]
    parts.fibre_reference = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64).repeat(
        len(cells), 1
    )
    shell = PericardiumLayer.build(parts, points)
    # A deterministic non-unity provider isolates exact shadow application order.
    shell.shadowing = lambda points, *args, **kwargs: points.new_full((len(points),), 0.25)
    shell.shadowing_float32 = lambda points, *args, **kwargs: torch.full((len(points),), 0.25)
    shell.attenuations_from_materials = lambda materials: {"synthetic_control": 0.0}
    scene = Scene([shell, TextureLayer.build(parts, points)])
    p = protocol(
        elements=4,
        transmits=2,
        lines=3,
        samples_axial=8,
        frames=8,
        start_time_s=0,
        frame_interval_s=0.002,
        scatterers_per_mm3=0.00005,
        blood_scatterers_per_mm3=0.0001,
        motion_sampling="linear_saved_state",
        myocardial_backscatter_power=3.9,
        spectrum_support="full",
        surfaces=USSurfaces(enabled=True, density_per_mm2=0.002),
        realism=USRealism(
            pressure_boundary=1,
            myocardial_compartments=1,
            pericardial_outer_layer=1,
            pericardial_ownership=True,
            wall_blood_refill=0.75,
        ),
    )
    renderer = USRenderer(7, deposit="torch")
    prepared = renderer.prepare(
        parts, MaterialSet(assignment, materials), p, "cpu", frames[0], scene
    )
    master = prepared.scene["amplitude"].clone()
    surfaces = prepared.scene["surfaces"]
    assert "scene:pericardium:outer" in surfaces.summary
    capture = []
    original = prepared.engine.simulate_transmit

    def intercept(tx, positions, amplitude, **kwargs):
        payload = kwargs.get("pressure_boundary")
        mask = kwargs.get("myocardial_mask")
        if payload is not None:
            pre = prepared.scene["current_pre_shadow_amplitude"]
            assert pre.shape == amplitude.shape and torch.isfinite(pre).all()
            # Occupancy/source operations precede the same power-of-two shadow,
            # including dynamic blood; no division or zero recovery is needed.
            assert torch.equal(pre * 0.25, amplitude)
            pre_vectors = prepared.scene["current_pressure_boundary_pre_shadow"].coefficient_vectors
            assert torch.equal(pre_vectors * 0.25, payload.coefficient_vectors)
            payload.validate(positions)
            if mask is not None:
                assert not mask[payload.source_start :].any()
            assert not amplitude[payload.source_start :][surfaces.normal_orientation != 0].any()
            if mask is not None:
                capture.append((positions.shape[0], payload.coefficient_vectors.clone()))
        return original(tx, positions, amplitude, **kwargs)

    prepared.engine.simulate_transmit = intercept
    result = renderer.render(prepared, frames)
    assert result.bmode.shape[0] == 8 and torch.isfinite(result.bmode).all()
    # The spectral recursive full call includes its same pressure payload once;
    # the diffuse subset has none. All16 physical transmit calls are captured.
    assert len(capture) == 16
    assert all(torch.isfinite(vector).all() and vector.abs().max() > 0 for _, vector in capture)
    assert torch.equal(prepared.scene["amplitude"], master)
    info = result.metadata()["scatterers"]["realism_sources"]
    assert info["pressure_boundary"]["strength"] == 1
    assert info["myocardial_compartments"]["conditional_variance_relative_error"] < 1e-6
    assert info["pericardial_outer_layer"]["strength"] == 1
    assert info["scene_ownership"]["query_evaluations"] > 0
    assert scene.layers[0].us_outer_layer_strength == 0


def test_fresh_initial_interface_packet_includes_actual_families_and_later_geometry_is_live():
    import pytest

    from cardioforger.imaging.us.realism_scene_runtime import bind_seed_interfaces

    calls = []
    triangle = torch.tensor([[0, 1, 2]])

    class LiveScene:
        def interfaces(self, frame):
            calls.append(frame.time_s)
            value = torch.full((3, 3), float(len(calls)), dtype=torch.float64)
            return [
                LayerInterface(
                    "pericardium:outer",
                    value,
                    triangle,
                    "a",
                    "b",
                    True,
                    _normal_valid_provider=lambda: torch.tensor([True]),
                    amplitude_scale=2,
                )
            ]

    scene = LiveScene()
    first = NS(time_s=1.0, source_identity="saved-first")
    bound = bind_seed_interfaces(scene, first)
    a = bound.interfaces(first)
    b = bound.interfaces(first)
    assert calls == [1.0] and a is b
    assert a[0].amplitude_scale == 2 and a[0].normal_validity().tolist() == [True]
    assert bound.initial_interface_binding["families"] == ["pericardium:outer"]
    later = bound.interfaces(NS(time_s=2.0, source_identity="saved-later"))
    assert calls == [1.0, 2.0] and not torch.equal(a[0].positions, later[0].positions)
    positions = object()
    third = NS(time_s=3.0, source_identity="saved-third", positions_m=positions)
    assert bound.interfaces(third) is bound.interfaces(third) and calls == [1.0, 2.0, 3.0]
    moved = NS(time_s=3.0, source_identity="saved-third", positions_m=object())
    bound.interfaces(moved)
    assert calls == [1.0, 2.0, 3.0, 3.0]  # a different vertex array is never served from cache
    with pytest.raises(ValueError, match="identity"):
        bound.interfaces(NS(time_s=1.0, source_identity="wrong-source"))
    assert not hasattr(scene, "initial_interface_binding")
