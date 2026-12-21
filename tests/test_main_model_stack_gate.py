"""Reject mislabeled ring-valve root bindings."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from cardioforger.core import default_stack, main_simulation

PROFILE = Path(main_simulation.__file__).with_name("configs") / "main_simulation_full_stack_v1.json"


@pytest.fixture
def ring_case(tmp_path):
    data = tmp_path / "candidate"
    case = data / "prepared/mechanics/case.npz"
    case.parent.mkdir(parents=True)
    np.savez(case, triangles=[[0, 1, 2], [0, 2, 3], [4, 5, 6]], surface_ids=[175, 175, 178])
    directory = data / default_stack.RING_DIRECTORY
    directory.mkdir()
    arrays = {}
    for name, nodes in (("aortic", [[2, 1, 0], [3, 0, 2]]), ("pulmonary", [[4, 5, 6]])):
        arrays[name] = dict(
            wall_lumen_nodes=np.array(nodes),
            wall_barycentric=np.tile([0.2, 0.3, 0.5], (len(nodes), 1)),
            root_vertices_m=np.zeros((len(nodes), 3)),
        )
    arrays.update(mitral={}, tricuspid={})
    manifest = {
        "schema": "right-valve-shells-v1",
        "case_npz_sha256": hashlib.sha256(case.read_bytes()).hexdigest(),
        "aortic": {"wall_fit": {"lumen_surface": 175}},
        "pulmonary": {"wall_fit": {"lumen_surface": 178}},
    }

    def save():
        manifest["files_sha256"] = {}
        for name, values in arrays.items():
            path = directory / f"{name}.npz"
            np.savez(path, **values)
            manifest["files_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        (directory / "right-valves.json").write_text(json.dumps(manifest))

    save()
    return data, arrays, manifest, save


def test_ring_identity_checks_actual_faces_including_equivalent_vertex_order(ring_case):
    data, _, _, _ = ring_case
    result = default_stack.ring_identity(data)
    assert result["root_bindings"] == {"aortic": 175, "pulmonary": 178}
    assert len(result["files_sha256"]) == 4


@pytest.mark.parametrize("kind", ["other_lumen", "same_surface_nodes_but_not_a_face"])
def test_valid_file_hashes_and_claimed_surface_do_not_hide_wrong_binding(ring_case, kind):
    data, arrays, _, save = ring_case
    arrays["aortic"]["wall_lumen_nodes"][0] = [4, 5, 6] if kind == "other_lumen" else [0, 1, 3]
    save()  # Every recorded file hash is valid; topology itself must be checked.
    with pytest.raises(ValueError, match="aortic binding triangles are not on lumen 175"):
        default_stack.ring_identity(data)


def test_binding_surface_report_must_match_the_physical_contract(ring_case):
    data, _, manifest, save = ring_case
    manifest["pulmonary"]["wall_fit"]["lumen_surface"] = 175
    save()
    with pytest.raises(ValueError, match="pulmonary must record its binding to lumen 178"):
        default_stack.ring_identity(data)


@pytest.mark.parametrize("kind", ["missing", "empty", "fractional_nodes", "wrong_root_count"])
def test_binding_arrays_must_be_present_nonempty_and_correspond_to_root_vertices(ring_case, kind):
    data, arrays, _, save = ring_case
    saved = arrays["pulmonary"]
    if kind == "missing":
        del saved["wall_lumen_nodes"]
    elif kind == "empty":
        saved["wall_lumen_nodes"] = np.empty((0, 3), dtype=int)
    elif kind == "fractional_nodes":
        saved["wall_lumen_nodes"] = saved["wall_lumen_nodes"].astype(float)
    else:
        saved["root_vertices_m"] = np.zeros((2, 3))
    save()
    with pytest.raises(ValueError, match="pulmonary has invalid binding arrays"):
        default_stack.ring_identity(data)


@pytest.mark.parametrize("weights", [[np.nan, 0, 1], [0, 0, 0], [-0.1, 0.6, 0.5]])
def test_binding_weights_cannot_invalidate_a_correct_surface_triangle(ring_case, weights):
    data, arrays, _, save = ring_case
    arrays["pulmonary"]["wall_barycentric"][0] = weights
    save()
    with pytest.raises(ValueError, match="invalid lumen barycentric"):
        default_stack.ring_identity(data)
