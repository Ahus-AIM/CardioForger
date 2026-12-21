"""PV anatomy dispatch reuses direct P1 geometry without changing older arrays."""

import numpy as np
import pytest

from cardioforger.valves.aortic_connected_lumen import refit_aortic_connected_lumen
from cardioforger.valves.pulmonary_connected_lumen import (
    POLICY,
    PROVENANCE_KEY,
    build_native_pulmonary_hinge,
    connected_pulmonary_support,
    native_pulmonary_cuff_support,
)
from tests.test_aortic_connected_lumen import tube_fixture


def pulmonary_fixture():
    case, arrays = tube_fixture()
    case["initial_position"] *= 0.1
    for key in ("root_vertices_m", "reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        arrays[key] *= 0.1
    arrays.update(
        vertex_thickness_m=np.full(5, 0.000045),
        thickness_scale=np.ones(5),
        triangle_leaflet_ids=np.zeros(4, dtype=np.int64),
    )
    arrays, _ = refit_aortic_connected_lumen(case, arrays)
    del arrays["aortic_connected_lumen_provenance_json"]
    old = case["surface_ids"].copy()
    for before, after in ((175, 178), (176, 177), (173, 174)):
        case["surface_ids"][old == before] = after
    return case, arrays


def test_pulmonary_descriptor_uses_exact_main178_and_excludes_pocket_and_caps():
    case, _ = pulmonary_fixture()
    main, report = connected_pulmonary_support(case)
    cuff, _ = native_pulmonary_cuff_support(case)
    assert len(main) == 32
    np.testing.assert_array_equal(cuff, main)
    assert not np.isin(main, np.arange(26, 30)).any()
    assert report["surface_ids"] == {"lateral": 178, "distal": 177, "proximal": 174}


def test_shared_direct_repair_keeps_cage_bases_and_inputs_literal():
    case, arrays = pulmonary_fixture()
    before = {key: value.copy() for key, value in arrays.items()}
    out, report = build_native_pulmonary_hinge(case, arrays, case_identity="manufactured")
    assert str(out["native_hinge_policy"]) == POLICY
    assert PROVENANCE_KEY in out and "aortic_connected_lumen_provenance_json" not in out
    assert report["runtime_scope"] == "case-reference-held-component-only"
    assert not report["registration_cage_refit"]
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], before[key])
    for key in ("root_vertices_m", "root_triangles"):
        np.testing.assert_array_equal(out[key], arrays[key])
    fixed = out["native_hinge_vertex_ids"]
    source = case["initial_position"][out["native_hinge_source_nodes"]]
    targets = np.einsum("vk,vkc->vc", out["native_hinge_barycentric"], source)
    np.testing.assert_allclose(out["reference_vertices_m"][fixed], targets, atol=1e-14)
    for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        np.testing.assert_array_equal(
            out[key][arrays["basal_leaflet_vertex_ids"]],
            arrays[key][arrays["basal_leaflet_vertex_ids"]],
        )


def test_pocket_cage_is_rejected_instead_of_becoming_attachment_authority():
    case, arrays = pulmonary_fixture()
    arrays["wall_lumen_nodes"][0] = [26, 28, 27]
    with pytest.raises(ValueError, match="only native main178"):
        build_native_pulmonary_hinge(case, arrays, case_identity="manufactured")
