"""The pulmonary trunk patch: a rule on the template, applied to the prepared case."""

import json
from pathlib import Path

import numpy as np
import pytest

from cardioforger.components.ct_mesh import template_patch
from cardioforger.components.ct_mesh.template_patch import TemplatePatchError
from cardioforger.core.artifacts import data_root

SPEC = {
    "version": 1,
    "tissue_label": 40,
    "seed_nodes": [10, 11],
    "scale": {"a": 3.0, "k": 3.0},
    "template": {"cells_touching_seeds": 2, "cells": 5},
}


def small_mesh(labels=None):
    # a strip of tetrahedra along nodes 0..9, two of which touch the seeds 10 and 11:
    #   t0 (7,8,9,12) outside, t1 (8,9,10,13) touches 10, t2 (9,10,11,14) touches 10 and 11,
    #   t3 (13,14,15,16) shares nodes 13 and 14 with them, t4 (12,14,17,18) shares 12 and 14,
    #   t5 (20,21,22,23) far away
    cells = np.array(
        [
            [7, 8, 9, 12],
            [8, 9, 10, 13],
            [9, 10, 11, 14],
            [13, 14, 15, 16],
            [12, 14, 17, 18],
            [20, 21, 22, 23],
        ]
    )
    return cells, np.full(len(cells), 40) if labels is None else np.array(labels)


def test_rule_selects_the_tets_that_share_a_node_with_a_tet_touching_a_seed():
    cells, labels = small_mesh()
    touching, patch = template_patch.patch_cells(cells, labels, SPEC)
    assert touching.tolist() == [1, 2]
    # t0 shares 8, 9 (and 12 with t4) ... t0..t4 are the neighbors of t1/t2; t5 is not
    assert patch.tolist() == [0, 1, 2, 3, 4]


def test_a_mesh_without_the_seed_nodes_is_not_the_template():
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    assert template_patch.patch_cells(cells, np.full(2, 40), SPEC) is None


@pytest.mark.parametrize(
    "labels, message",
    [
        ([40, 40, 40, 40, 31, 40], r"patch has 5 tetrahedra \(labels \[31, 40\]\)"),
        ([40, 31, 40, 40, 40, 40], r"touch the seed nodes .*labels \[31, 40\]"),
    ],
)
def test_a_wrong_tissue_label_is_refused_by_name(labels, message):
    cells, labels = small_mesh(labels)
    with pytest.raises(TemplatePatchError, match=message):
        template_patch.patch_cells(cells, labels, SPEC)


def test_far_more_or_fewer_tets_than_the_template_is_refused_by_name():
    cells, labels = small_mesh()
    more = np.vstack([cells, [[10, 30, 31, 32]]])  # a third tet touches a seed
    with pytest.raises(TemplatePatchError, match="3 tetrahedra touch the seed nodes"):
        template_patch.patch_cells(more, np.full(len(more), 40), SPEC)
    fewer = {**SPEC, "template": {"cells_touching_seeds": 2, "cells": 12}}
    with pytest.raises(TemplatePatchError, match="the patch has 5 tetrahedra"):
        template_patch.patch_cells(cells, labels, fewer)


def write_case(folder, cells, labels):
    folder.mkdir()
    parameters = np.zeros((len(cells), 12))
    parameters[:, 1], parameters[:, 2], parameters[:, 10] = 15180.0, 650e3, labels
    np.savez(
        folder / "case.npz", cells=cells, parameters=parameters, volume=np.full(len(cells), 1e-9)
    )
    (folder / "case.json").write_text(json.dumps({"units": "metres"}))
    return folder


def test_apply_scales_a_and_k_of_the_patch_only_and_records_it(tmp_path):
    cells, labels = small_mesh()
    case = write_case(tmp_path / "case", cells, labels)
    record = template_patch.apply(case, SPEC)
    assert record["cells"] == 5 and record["cells_touching_seeds"] == 2
    assert record["volume_mm3"] == pytest.approx(5.0)
    with np.load(case / "case.npz") as store:
        parameters = store["parameters"]
    assert (
        parameters[:5, 1].tolist() == [45540.0] * 5 and parameters[:5, 2].tolist() == [1.95e6] * 5
    )
    assert parameters[5, 1] == 15180.0 and parameters[5, 2] == 650e3
    assert json.loads((case / "case.json").read_text())["pulmonary_trunk_patch"] == record
    with pytest.raises(TemplatePatchError, match="already carries"):
        template_patch.apply(case, SPEC)  # never scaled twice


def test_require_refuses_a_template_route_heart_without_the_patch(tmp_path):
    cells = np.array([[0, 1, 2, 3]])
    case = write_case(tmp_path / "case", cells, np.array([40]))
    assert template_patch.apply(case, SPEC) is None
    with pytest.raises(TemplatePatchError, match="must carry the patch"):
        template_patch.require(case)


def test_the_patch_is_part_of_the_case_metadata_that_enters_the_checkpoint_identity(tmp_path):
    cells, labels = small_mesh()
    case = write_case(tmp_path / "case", cells, labels)
    before = json.loads((case / "case.json").read_text())
    template_patch.apply(case, SPEC)
    after = json.loads((case / "case.json").read_text())
    assert before != after and set(after) - set(before) == {"pulmonary_trunk_patch"}


def test_the_template_specification_is_the_documented_rule():
    spec = template_patch.specification()
    assert spec["seed_nodes"] == [59153, 59154] and spec["scale"] == {"a": 3.0, "k": 3.0}
    assert spec["template"] == {"cells_touching_seeds": 20, "cells": 75}


BOOTSTRAP = Path(__file__).resolve().parents[1] / "bootstrap"
HEART_PACKS = sorted(BOOTSTRAP.glob("ct*-mesh/heart.npz.xz"))


def test_the_patch_reaches_the_solver_arrays_of_the_template_heart(tmp_path):
    from cardioforger.components.ct_mesh import export
    from cardioforger.components.ct_mesh.contract import CandidateMesh
    from cardioforger.components.ct_mesh.pipeline import DEFAULT_SETTINGS
    from cardioforger.core.case import load_case

    template = data_root() / "ct250-mesh/joint-vessels-v5-cs.npz"
    if not template.is_file() or not DEFAULT_SETTINGS.is_file():
        pytest.skip(f"unpacked packages missing: {template} or {DEFAULT_SETTINGS}")
    with np.load(template, allow_pickle=True) as store:
        mesh = CandidateMesh(
            nodes=store["nodes"],
            cells=store["cells"],
            labels=store["labels"],
            triangles=store["triangles"],
            surface_ids=store["surface_ids"],
            basis=np.tile(np.eye(3), (len(store["cells"]), 1, 1)),
            source=str(template),
        )
    export.export_candidate(mesh, tmp_path / "export", DEFAULT_SETTINGS, check=False)
    case_dir = export.prepare_exported(tmp_path / "export", tmp_path / "case")
    parameters = load_case(case_dir, device="cpu").parameters.numpy()
    _, patch = template_patch.patch_cells(mesh.cells, mesh.labels)
    wall = np.flatnonzero(mesh.labels == 40)
    rest = np.setdiff1d(wall, patch)
    assert np.unique(parameters[rest, 1]).tolist() == [15180.0]
    assert np.unique(parameters[patch, 1]).tolist() == [3 * 15180.0]
    assert np.unique(parameters[patch, 2]).tolist() == [3 * 650e3]
    record = json.loads((case_dir / "case.json").read_text())["pulmonary_trunk_patch"]
    assert record["cells"] == 75


def test_excised_patch_is_proven_by_retained_parent_cells_not_compact_ids():
    cells, labels = small_mesh()
    parent = dict(cells=cells, labels=labels, groups=np.repeat("PA", len(labels)))
    # The two original seed numbers are now part of the pad.
    compact = np.array([[0, 1, 2, 3], [10, 11, 12, 13]])
    current = np.array([40, 60])
    ancestry = template_patch.pulmonary_ancestry(
        dict(cells=compact, groups=np.array(["PA", "pad"]), pa_parent_cells=np.array([5]))
    )
    receipt = template_patch._excised_patch(compact, current, ancestry, parent, SPEC)
    assert receipt["cells"] == 0 and receipt["parent_cells"] == 5 and receipt["status"] == "excised"
    with pytest.raises(TemplatePatchError, match="mapped patch"):
        template_patch._excised_patch(compact, current, dict(ancestry, parent=[1]), parent, SPEC)
    with pytest.raises(TemplatePatchError, match="mismatch"):
        template_patch._excised_patch(compact[::-1], current, ancestry, parent, SPEC)
