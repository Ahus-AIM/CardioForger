"""Source ownership controls; no native geometry or clinical validation."""

from types import SimpleNamespace as NS

import pytest
import torch
from imaging_support import devices, make_frame
from test_imaging_us import roles_and_materials, us_mesh, us_parts
from test_imaging_us_motion import protocol

from cardioforger.imaging.materials import MaterialSet
from cardioforger.imaging.scene.layer import LayerScatterers, Scene
from cardioforger.imaging.us.renderer import USRenderer
from cardioforger.imaging.us.scene_ownership import SceneMaterialOwnership


@pytest.mark.parametrize("device", devices())
def test_only_original_surround_rows_and_sequential_material_queries(device):
    calls = []

    class Provider:
        def __init__(self, name, label, replacement):
            self.name, self.label, self.replacement = name, label, replacement

        def material_at(self, points, frame, base_part_id, *, backend):
            calls.append((self.name, points.clone(), base_part_id.clone(), frame.time_s, backend))
            return torch.where(base_part_id == self.label, self.replacement, base_part_id)

    parts = NS(labels=torch.tensor([60, 30, 61, 34, 60], device=device))
    # Includes a repeated owning element: every source row, not each tet, is classified.
    tissue = NS(element=torch.tensor([1, 0, 2, 3, 0], device=device))
    scene = NS(layers=[Provider("first", 60, 2001), NS(name="without"), Provider("next", 61, 2003)])
    consumer = SceneMaterialOwnership(parts, tissue, scene, device)
    points = torch.arange(15, dtype=torch.float64, device=device).reshape(5, 3)
    before = points.clone()
    frame = NS(time_s=0.004, source_identity="saved-source")
    selected = consumer.replacement_mask(1, frame, points)
    assert consumer.indices.tolist() == [1, 2, 4]
    assert selected.tolist() == [True, True, True]
    assert torch.equal(points, before)
    assert calls[0][2].dtype == torch.int32
    assert calls[0][2].tolist() == [60, 61, 60]
    assert calls[1][2].tolist() == [2001, 61, 2001]
    assert all(torch.equal(row[1], points[consumer.indices]) for row in calls)
    assert all(row[3:] == (0.004, "auto") for row in calls)
    assert consumer.original_ids.tolist() == [60, 61, 60]
    meta = consumer.metadata()
    assert meta["providers_in_order"] == ["first", "next"]
    assert meta["layers_without_provider"] == ["without"]
    assert meta["provider_count"] == 2 and meta["layers_without_provider_count"] == 1
    assert meta["source_frames"][0]["removed_sources"] == 3
    assert meta["source_frames"][0]["provider_changed_ids"] == {"first": 2, "next": 1}


@pytest.mark.parametrize("wrong", ["dtype", "shape", "device"])
def test_invalid_material_query_contract_is_rejected(wrong):
    def bad(points, frame, base, *, backend):
        if wrong == "dtype":
            return base.long()
        if wrong == "shape":
            return base[:, None]
        return torch.empty_like(base, device="meta")

    consumer = SceneMaterialOwnership(
        NS(labels=torch.tensor([60])),
        NS(element=torch.tensor([0])),
        NS(layers=[NS(name="invalid", material_at=bad)]),
        "cpu",
    )
    with pytest.raises(ValueError, match="same-device int32"):
        consumer.replacement_mask(0, NS(time_s=0), torch.zeros((1, 3)))


@pytest.mark.parametrize("scene", [None, NS(layers=[NS(name="unavailable")])])
def test_no_provider_retains_sources_with_explicit_unavailable_metadata(scene):
    consumer = SceneMaterialOwnership(
        NS(labels=torch.tensor([60, 61])), NS(element=torch.tensor([0, 1])), scene, "cpu"
    )
    assert not consumer.has_queries
    assert not consumer.replacement_mask(0, NS(time_s=0), torch.ones((2, 3))).any()
    meta = consumer.metadata()
    assert not meta["query_available"] and meta["source_frames"][0]["queried_sources"] == 0
    assert meta["source_frames"][0]["removed_sources"] == 0


def test_no_eligible_rows_bypasses_provider():
    def forbidden(*args, **kwargs):
        raise AssertionError("No original label60/61 source can be queried")

    consumer = SceneMaterialOwnership(
        NS(labels=torch.tensor([30, 31, 34, 130])),
        NS(element=torch.arange(4)),
        NS(layers=[NS(name="unused", material_at=forbidden)]),
        "cpu",
    )
    assert not consumer.has_queries
    assert consumer.replacement_mask(0, NS(time_s=0), torch.ones((4, 3))).numel() == 0


class MockLayer:
    name, identity, part_names, epicardial_outside_role = "mock_material", "mock1", (), None

    def __init__(self):
        self.calls = []

    def material_at(self, points, frame, base_part_id, *, backend="auto"):
        self.calls.append((frame.time_s, len(points)))
        replace_ids = (base_part_id == 60) | ((base_part_id == 61) & (frame.time_s > 0))
        return torch.where(replace_ids, 2001, base_part_id)

    def scatterers(self, density, seed):
        return LayerScatterers(
            torch.empty(0, dtype=torch.int32), {}, seed, lambda frame: torch.empty((0, 3))
        )

    def interfaces(self, frame):
        return []

    def metadata(self):
        return {"name": self.name, "identity": self.identity}


def render_case(mode, *, start=0.0):
    points, cells, labels, surfaces = us_mesh()
    labels[:120], labels[120:240] = 60, 61
    assignment, materials = roles_and_materials()
    parts = us_parts(points, cells, labels, surfaces, assignment.wall_bands_m())
    frames = [make_frame(points, time) for time in (0.0, 0.004, 0.008)]
    layer = MockLayer()
    scene = Scene([layer])
    p = protocol(
        start_time_s=start,
        transmits=1,
        frame_interval_s=0.02,
        motion_sampling="linear_saved_state",
        scatterers_per_mm3=0.002,
        scene_material_ownership=mode,
    )
    renderer = USRenderer(7, blood_without_flow="static")
    prepared = renderer.prepare(
        parts, MaterialSet(assignment, materials), p, "cpu", frames[0], scene
    )
    capture = []
    original = prepared.engine.simulate_transmit

    def intercept(tx, position, amplitude):
        capture.append((position.clone(), amplitude.clone()))
        return original(tx, position, amplitude)

    prepared.engine.simulate_transmit = intercept
    result = renderer.render(prepared, frames)
    source_labels = parts.labels[prepared.scene["tissue"].element]
    assert (source_labels == 60).any() and (source_labels == 61).any()
    return prepared, result, capture[0], source_labels, layer


def test_renderer_default_bypass_and_endpoint_interpolated_suppression():
    reference, old, (old_points, old_amp), labels, provider = render_case("legacy", start=0.002)
    enabled, new, (new_points, new_amp), new_labels, provider2 = render_case(
        "replace_surround", start=0.002
    )
    assert provider.calls == []
    assert "scene_material_ownership" not in old.metadata()["scatterers"]
    assert torch.equal(labels, new_labels) and torch.equal(old_points, new_points)
    expected = old_amp.clone()
    rows60, rows61 = torch.nonzero(labels == 60).flatten(), torch.nonzero(labels == 61).flatten()
    expected[rows60] = 0
    expected[rows61] *= 0.5  # endpoint61 unclaimed at0; owned at4ms
    assert torch.equal(new_amp, expected)
    assert torch.equal(reference.scene["amplitude"], enabled.scene["amplitude"])
    assert provider2.calls == [(0.0, len(rows60) + len(rows61)), (0.004, len(rows60) + len(rows61))]
    meta = new.metadata()["scatterers"]["scene_material_ownership"]
    assert [row["removed_sources"] for row in meta["source_frames"]] == [
        len(rows60),
        len(rows60) + len(rows61),
    ]
    assert meta["query_evaluations"] == 2
