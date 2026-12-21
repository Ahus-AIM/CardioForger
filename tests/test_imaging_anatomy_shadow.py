"""One-way categorical attenuation keeps actual frequency and material power."""

from types import SimpleNamespace

import pytest
import torch

from cardioforger.imaging.scene.anatomy import AnatomyLayer
from cardioforger.imaging.us.realism_paths import AnatomyShadowPaths, ThoraxShadowPaths


@pytest.mark.parametrize("power", [1.0, 1.1, 2.0])
@pytest.mark.parametrize("frequency", [2.5e6, 5e6])
def test_one_way_matches_analytic_material_law_and_roundtrip(power, frequency):
    pid = 1
    role = SimpleNamespace(attenuation_db_cm_at_1mhz=0.8, attenuation_power=power)
    layer = object.__new__(AnatomyLayer)
    layer.anatomy_identity = "fixture"
    layer.part_names = ["scene:fitted_chest:Rib 1"]
    from cardioforger.imaging import parts

    pid = parts.ADDED_SCENE_PART_IDS[layer.part_names[0]]
    layer._acoustic_roles = {layer.part_names[0]: role}
    layer._at = lambda points: torch.full((len(points),), pid, dtype=torch.int32)
    provider = AnatomyShadowPaths(layer, [0, 0, 0], torch.eye(3), 0.0, frequency, None, 0.5)
    points = torch.tensor([[0.0, 0.0, 0.10]], dtype=torch.float64)
    value = provider(points, torch.zeros(1))[0, 0]
    excess = max(0.8 * (frequency / 1e6) ** power - 0.5 * frequency / 1e6, 0)
    expected = 10 ** (-10 * excess / 20)
    assert value.item() == pytest.approx(expected, rel=2e-6)
    roundtrip = layer.shadowing_batched(
        points, torch.zeros((1, 3)), 0.0, frequency, None, baseline_db_cm_mhz=0.5
    )
    assert value.square().item() == pytest.approx(roundtrip.item(), rel=3e-6)
    changed = provider.at_frequency(frequency / 2)
    assert changed.frequency == frequency / 2 and provider.frequency == frequency
    assert changed(points, torch.zeros(1))[0, 0] >= value


def test_legacy_unqualified_chest_and_fixed_geometry_guards_remain():
    layer = SimpleNamespace(name="chest")
    provider = ThoraxShadowPaths(layer, [0, 0, 0], torch.eye(3), 0.0, 5e6, {}, 0.5)
    with pytest.raises(NotImplementedError, match="not qualified"):
        provider.at_frequency(2.5e6)
