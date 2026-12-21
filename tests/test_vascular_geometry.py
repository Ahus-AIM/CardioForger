import copy
import json
from itertools import pairwise

import numpy as np
import pytest

from cardioforger.anatomy.vascular_geometry import (
    load_spec,
    split_polyline,
    stations,
)
from cardioforger.core.artifacts import artifact_root

REAL_CASE = artifact_root() / "cardiac/prepared-inputs/prepared/mechanics"


def test_splitting_a_bent_vessel_preserves_geometry_length_radius_and_junctions():
    p = np.array([[0, 0, 0], [0.01, 0, 0], [0.01, 0.02, 0]])
    r = np.array([0.002, 0.0018, 0.001])
    rows = split_polyline(p, r, (0.2, 0.6))
    assert sum(stations(q)[-1] for q, _, _ in rows) == pytest.approx(0.03)
    assert rows[1][2] == pytest.approx(0.006)
    for (before, radius_before, _), (after, radius_after, _) in pairwise(rows):
        assert np.array_equal(before[-1], after[0])
        assert radius_before[-1] == radius_after[0]
    assert np.array_equal(rows[0][0][0], p[0])
    assert np.array_equal(rows[-1][0][-1], p[-1])


@pytest.mark.parametrize("fractions", [(0,), (1,), (0.6, 0.2), (0.2, 0.2), (np.nan,)])
def test_bad_split_locations_fail(fractions):
    with pytest.raises(ValueError, match="Split fractions"):
        split_polyline(np.array([[0, 0, 0], [1, 0, 0]]), np.ones(2), fractions)


@pytest.mark.parametrize("dominance", ["right", "left"])
def test_template_records_dominance_and_primary_provenance(dominance):
    spec = load_spec(dominance=dominance)
    assert spec["dominance"] == dominance
    assert len(spec["source_sha256"]) == 64
    assert any("pubmed.ncbi.nlm.nih.gov" in r["url"] for r in spec["references"])
    assert "No patient-specific" in spec["provenance"]


@pytest.mark.parametrize(
    "change",
    [{"dominance": "codominant"}, {"schema": 9}, {"control_step_m": float("nan")}, {"wall_m": 0}],
)
def test_invalid_template_is_not_silently_interpreted(change, tmp_path):
    spec = copy.deepcopy(load_spec())
    spec.pop("source_sha256")
    spec.update(change)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        load_spec(path)
