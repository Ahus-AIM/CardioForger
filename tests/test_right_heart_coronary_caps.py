"""Right-heart replay of CT meshes with coronary venous mouths (cap surface 187) and tiny caps."""

import numpy as np

from cardioforger.core.artifacts import artifact_root
from cardioforger.flow import connected_flow_geometry as G
from cardioforger.flow.right_heart_geometry import (
    RIGHT_EXTERNAL_GROUP_IDS,
    _orifice_right_parts,
    right_external_group_ids,
    right_vein_cap_surfaces,
)

CT = artifact_root() / "cardiac"
V5_CASE = CT / "ct-v5-startup/v5-fix/preparation/250/launch-prepared/mechanics/case.npz"
# Older case 250 of the CT cohort: caval caps 181, 182 and no surface 187
CAVAL_ONLY_CASE = CT / "ct-mesh-cohort/morph3/pipe/250/250/launch-prepared/mechanics/case.npz"


def _fan_cap(sides, radius):
    """Planar regular polygon rim (metres) and its rim-only cap (a fan from vertex 0)."""
    angle = np.arange(sides) * 2 * np.pi / sides
    rim_xyz = np.stack((radius * np.cos(angle), radius * np.sin(angle), np.zeros(sides)), 1)
    cap = np.stack((np.zeros(sides - 2, int), np.arange(1, sides - 1), np.arange(2, sides)), 1)
    return rim_xyz, cap, np.arange(sides)


def test_cap_narrower_than_the_lattice_gets_one_virtual_node_at_the_vertex_mean():
    reference, cap, rim = _fan_cap(8, 1.2e-3)
    built = G._lattice_cap(reference, cap, rim)
    assert built is not None
    simplices, weights, _ = built
    assert len(simplices) == 8 and weights.shape == (1, 8)
    assert np.allclose(weights, 1 / 8) and np.isclose(weights.sum(), 1.0)
    assert (simplices == 8).sum() == 8  # every triangle holds the virtual node
    # the rim keeps its orientation and every rim edge is present
    edges = {(int(s[k]), int(s[(k + 1) % 3])) for s in simplices for k in range(3)}
    assert all((i, (i + 1) % 8) in edges for i in range(8))
    assert G._rim(simplices).tolist() == list(range(8))


def test_wide_cap_still_uses_the_lattice():
    reference, cap, rim = _fan_cap(24, 8e-3)
    _simplices, weights, spacing = G._lattice_cap(reference, cap, rim)
    assert len(weights) > 10 and 2.0e-3 <= spacing <= 2.5e-3
    assert np.allclose(weights.sum(1), 1.0)


def test_vein_cap_surfaces_follow_the_case():
    assert right_vein_cap_surfaces([130, 132, 181, 182]) == (181, 182)
    assert right_vein_cap_surfaces([130, 132, 181, 182, 187]) == (181, 182, 187)
    assert right_vein_cap_surfaces([130, 132, 187]) == (181, 182)  # no caval caps: refused later
    assert right_external_group_ids(np.array([0, 2, 4, 5])) == RIGHT_EXTERNAL_GROUP_IDS
    assert right_external_group_ids(np.array([0, 2, 4, 5, 6, 7, 8])) == (2, 4, 5, 6, 7, 8)


def _parts(path):
    with np.load(path, allow_pickle=False) as case:
        cells, tags = case["cells"], case["parameters"][:, 10].astype(int)
        parts = _orifice_right_parts(
            cells, tags, case["triangles"], case["surface_ids"], case["initial_position"]
        )
    return parts, parts[3]  # the unrefined case: faces' groups (selected faces, groups 0-5..)
