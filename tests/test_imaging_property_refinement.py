import hashlib
import json

import pytest
import torch

from cardioforger.imaging.property_refinement import (
    CLASSES,
    CTPropertyRefiner,
    PropertyResidual,
    anatomical_class,
)


def test_zero_residual_preserves_mapping_and_has_parameter_gradient():
    model = PropertyResidual(width=2)
    labels = torch.full((1, 9, 9, 9), CLASSES.index("group:ribs"), dtype=torch.long)
    baseline = torch.full(labels.shape, 700.0)
    result = model(labels, baseline)
    assert torch.equal(result, baseline)
    result.mean().backward()
    assert model.net[-1].bias.grad.abs().sum() > 0
    for hu in (-1024.0, 4000.0):
        extreme = torch.full(labels.shape, hu)
        assert torch.equal(model(labels, extreme), extreme)


def test_halo_tiles_match_full_volume_and_keep_gradients():
    torch.manual_seed(123)
    model = PropertyResidual(width=2)
    torch.nn.init.normal_(model.net[-1].weight, std=0.03)
    options = torch.tensor(
        [CLASSES.index(c) for c in ("group:ribs", "group:lung_lobes", "scene:fitted_chest:Liver")]
    )
    labels = options[torch.randint(0, 3, (13, 15, 12))]
    baseline = torch.full(labels.shape, 40.0, requires_grad=True)
    tiled = model.tiled(labels, baseline, tile=7)
    full = model(labels[None], baseline[None])[0]
    torch.testing.assert_close(tiled, full, atol=2e-5, rtol=2e-5)
    tiled.sum().backward()
    assert torch.isfinite(baseline.grad).all()
    assert baseline.grad.abs().sum() > 0


def test_untrained_fine_anatomy_is_distinct_and_preserved():
    assert anatomical_class("scene:trabeculae", "myocardium") == "scene:trabeculae"
    assert anatomical_class("scene:papillary_muscle", "myocardium") == "scene:papillary_muscle"
    assert anatomical_class("scene:chordae", "connective") == "scene:chordae"
    model = PropertyResidual(width=2)
    torch.nn.init.constant_(model.net[-1].bias, 1.0)
    labels = torch.tensor(
        [CLASSES.index(c) for c in ("lumen:LV", "scene:trabeculae", "scene:papillary_muscle")]
    ).reshape(1, 3, 1, 1)
    baseline = torch.full(labels.shape, 40.0)
    assert torch.equal(model(labels, baseline), baseline)


def test_loader_rejects_modified_weights(tmp_path):
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"original")
    spec = {
        "schema": 1,
        "checkpoint": "weights.pt",
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "strength": 1,
        "tile": 16,
        "provenance": "test",
    }
    config = tmp_path / "refinement.json"
    config.write_text(json.dumps(spec))
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        CTPropertyRefiner(config, "cpu")


def test_ct_uses_refined_properties_before_projection(tmp_path, monkeypatch):
    # Synthetic trained myocardial channel; production native myocardium is unsupported.
    from cardioforger.imaging import property_refinement

    original_scales = property_refinement.SCALES_HU
    monkeypatch.setattr(
        property_refinement,
        "SCALES_HU",
        tuple(
            150 if name == "30" else scale
            for name, scale in zip(CLASSES, original_scales, strict=True)
        ),
    )
    from test_imaging_ct_tensor_renderer import setup

    renderer, prepared, frames = setup(rich=False)
    original = renderer.render(prepared, frames)
    model = PropertyResidual(width=2)
    torch.nn.init.constant_(model.net[-1].bias, 0.5)
    checkpoint = tmp_path / "weights.pt"
    torch.save(
        {
            "schema": 1,
            "width": 2,
            "classes": list(CLASSES),
            "spacing_m": prepared.grid.spacing_m,
            "state_dict": model.state_dict(),
        },
        checkpoint,
    )
    config = tmp_path / "refinement.json"
    spec = {
        "schema": 1,
        "checkpoint": "weights.pt",
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "strength": 1,
        "tile": 8,
        "provenance": "synthetic integration test",
    }
    config.write_text(json.dumps(spec))
    renderer.property_refiner = CTPropertyRefiner(config, "cpu")
    refined = renderer.render(prepared, frames)
    assert refined.projections.sum() > original.projections.sum()
    assert refined.metadata()["property_refinement"]["sha256"] == spec["sha256"]
    with pytest.raises(ValueError, match="not yet qualified"):
        renderer.prepare_tensor(prepared, frames)
    renderer.property_refiner.spec["strength"] = 0
    restored = renderer.render(prepared, frames)
    torch.testing.assert_close(restored.projections, original.projections, atol=0, rtol=0)


def test_only_ribs_and_lung_lobes_share_neural_channels():
    from cardioforger.imaging import parts
    from cardioforger.imaging.property_anatomy import neural_name, source_name

    assert len(parts.CHEST_LABEL_NAMES) == 106
    assert len(set(parts.CHEST_PART_IDS.values())) == len(parts.CHEST_PART_IDS)
    prefix = "scene:fitted_chest:"
    assert neural_name(prefix + "Rib 1") == neural_name(prefix + "Rib 24")
    assert neural_name(prefix + "Vertebra 1") != neural_name(prefix + "Vertebra 2")
    assert neural_name(prefix + "Bone 554-3") != neural_name(prefix + "Bone 554-5")
    assert source_name("muscles", "left clavicle") == prefix + "Bone 554-5"
    assert source_name("vertebrae", "cervical vertebrae 1 (C1)") == prefix + "Vertebra 24"


def test_exact_tile_reuse_invalidates_for_inputs_and_weights():
    torch.manual_seed(22)
    model = PropertyResidual(width=2).requires_grad_(False)
    torch.nn.init.normal_(model.net[-1].weight, std=0.02)
    labels = torch.full((15, 15, 15), CLASSES.index("group:ribs"), dtype=torch.long)
    hu = torch.full(labels.shape, 700.0)
    cache = {}
    for change in range(3):
        if change == 1:
            hu[6, 6, 6] = 500.0
        if change == 2:
            model.net[-1].bias.add_(0.2)
        tiled = model.tiled(labels, hu, 8, cache=cache)
        full = model(labels[None], hu[None])[0]
        torch.testing.assert_close(tiled, full, rtol=2e-5, atol=2e-5)
        repeated = model.tiled(labels, hu, 8, cache=cache)
        assert torch.equal(tiled, repeated)
    with pytest.raises(ValueError, match="frozen"):
        model.tiled(labels, hu.requires_grad_(), 8, cache=cache)
