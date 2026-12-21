"""Simulated epicardial fat (label 2001) on the CT preparation: assembly, contract and pad."""

from dataclasses import replace

import numpy as np
import pytest

from cardioforger.components.ct_mesh import contract as C
from cardioforger.components.ct_mesh import fat_assembly, pad
from cardioforger.components.ct_mesh import fibres_validation as V


def _heart():
    nodes, cells, labels, triangles, ids = V.spheroid_phantom(700, 4)
    labels = np.where(labels == 34, 37, labels)
    return C.CandidateMesh(
        nodes, cells, labels, triangles, ids, np.tile(np.eye(3), (len(cells), 1, 1))
    )


def _with_fat(heart, thickness=0.003):
    """The heart plus a layer of fat cells extruded radially from its chamber epicardium."""
    patch, _ = pad.epicardial_patch(heart)
    n = len(heart.nodes)
    centre = heart.nodes.mean(0)
    radial = heart.nodes - centre
    outer = heart.nodes + thickness * radial / np.linalg.norm(radial, axis=1, keepdims=True)
    cells, _ = pad.prism_tetrahedra(patch, n)
    cells, _ = pad._orient(np.vstack([heart.nodes, outer]), cells)
    used = np.unique(cells[cells >= n])
    renumber = np.arange(2 * n)
    renumber[used] = n + np.arange(len(used))
    cells = renumber[cells]
    cells = np.vstack([heart.cells, cells])
    fat_count = len(cells) - len(heart.cells)
    return replace(
        heart,
        nodes=np.vstack([heart.nodes, outer[used - n]]),
        cells=cells,
        labels=np.concatenate([heart.labels, np.full(fat_count, C.FAT)]),
        basis=np.tile(np.eye(3), (len(cells), 1, 1)),
    )


@pytest.fixture(scope="module")
def heart():
    return _heart()


@pytest.fixture(scope="module")
def fat(heart):
    return _with_fat(heart)


@pytest.fixture(scope="module")
def pads(heart, fat):
    return pad.build_pad(heart), pad.build_pad(fat)


def _statuses(report):
    return {check.name: check.status for check in report.checks}


def test_a_mesh_without_fat_is_padded_by_the_unchanged_builder(heart, pads):
    without, _ = pads
    assert C.FAT not in set(without.mesh.labels)
    assert "fat" not in without.record


def test_the_pad_under_fat_is_the_pad_without_fat(heart, fat, pads):
    without, under = pads
    shift = len(fat.nodes) - len(heart.nodes)  # the pad's nodes follow the fat's
    pad_cells = len(without.mesh.cells) - len(heart.cells)
    assert len(under.mesh.cells) == len(without.mesh.cells) + (len(fat.cells) - len(heart.cells))
    assert np.array_equal(
        under.mesh.nodes[len(fat.nodes) :], without.mesh.nodes[len(heart.nodes) :]
    )
    same = under.mesh.cells[: len(heart.cells) + pad_cells]
    expected = without.mesh.cells.copy()
    expected[expected >= len(heart.nodes)] += shift
    assert np.array_equal(same, expected)
    assert np.array_equal(under.mesh.labels[: len(expected)], without.mesh.labels)
    fat_part = under.mesh.labels[len(expected) :]
    assert (fat_part == C.FAT).all() and len(fat_part) == (fat.labels == C.FAT).sum()
    assert np.array_equal(under.mesh.cells[len(expected) :], fat.cells[len(heart.cells) :])
    assert 0.0 < under.record["fat"]["pad_samples_inside_fat_fraction"] < 1.0


def test_fat_without_a_sac_is_admitted_and_changes_no_other_check(heart, fat, pads):
    without, under = pads
    for stage, a, b in (
        ("candidate", heart, fat),
        ("case", without.mesh, under.mesh),
    ):
        plain, fatty = C.check_mesh(a, stage=stage), C.check_mesh(b, stage=stage)
        assert _statuses(plain) == _statuses(fatty)
        assert fatty["labels_allowed"].status == C.PASS
        assert plain.counts() == fatty.counts()


def test_fat_labels_are_refused_in_a_stage_that_does_not_admit_them(heart):
    mesh = replace(heart, labels=np.where(heart.labels == 31, C.FAT + 1, heart.labels))
    assert C.check_mesh(mesh, stage="candidate")["labels_allowed"].status == C.FAIL


def test_assembly_appends_the_fat_behind_the_heart(tmp_path):
    heart_nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1.0]]) * 1e-3
    heart = {
        "nodes": heart_nodes,
        "cells": np.array([[0, 1, 2, 3]]),
        "labels": np.array([30]),
        "triangles": np.array([[0, 2, 1]]),
        "surface_ids": np.array([160]),
        "groups": np.array(["myocardium"]),
        "vessel_end_nodes": np.array([4]),
    }
    heart["cells"] = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    heart["labels"] = np.array([30, 30])
    heart["groups"] = np.array(["myocardium", "myocardium"])
    points = np.vstack([heart_nodes * 1e3, [[2, 2, 2.0]]])
    fat_cells = np.array([[1, 2, 4, 5]])
    np.savez(tmp_path / "heart.npz", **heart)
    np.savez(tmp_path / "fat.npz", points=points, fat_cells=fat_cells, void_cells=fat_cells[:0])
    record = fat_assembly.assemble(tmp_path / "heart.npz", tmp_path / "fat.npz", tmp_path / "o.npz")
    out = np.load(tmp_path / "o.npz")
    assert np.array_equal(out["nodes"][:5], heart_nodes)
    assert np.allclose(out["nodes"][5], 2e-3)
    assert np.array_equal(out["cells"][:2], heart["cells"])
    assert np.array_equal(out["cells"][2], fat_cells[0])
    assert list(out["labels"]) == [30, 30, C.FAT]
    assert list(out["groups"]) == ["myocardium", "myocardium", "fat"]
    assert np.array_equal(out["triangles"], heart["triangles"])
    assert np.array_equal(out["vessel_end_nodes"], heart["vessel_end_nodes"])
    assert record["fat_cells"] == 1 and record["max_heart_node_deviation_m"] < 1e-12


def test_assembly_refuses_a_fat_file_of_another_heart(tmp_path):
    nodes = np.eye(4, 3) * 1e-3
    np.savez(
        tmp_path / "heart.npz",
        nodes=nodes,
        cells=np.array([[0, 1, 2, 3]]),
        labels=np.array([30]),
        groups=np.array(["m"]),
    )
    np.savez(
        tmp_path / "fat.npz",
        points=np.vstack([nodes * 1e3 + 1.0, [[5, 5, 5.0]]]),
        fat_cells=np.array([[0, 1, 2, 4]]),
    )
    with pytest.raises(ValueError, match="not the heart's nodes"):
        fat_assembly.assemble(tmp_path / "heart.npz", tmp_path / "fat.npz", tmp_path / "o.npz")


# --------------------------------------------------------------- declared fat material
_TEMPLATE = (
    "<settings>M</settings>\n<Materials>\n<Mat_30>\n  <Type>Usyk</Type>\n</Mat_30>\n</Materials>\n"
)


def test_declared_fat_material_is_inserted_when_the_template_has_none(tmp_path):
    from cardioforger.components.ct_mesh import export, fat_material

    template = tmp_path / "template.xml"
    template.write_text(_TEMPLATE)
    out = tmp_path / "with-fat.xml"
    record = fat_material.with_declared_fat_material(template, out)
    assert export.material_labels(out) == {30, 2001}
    assert record["prior"]["shear_pa"] == 750.0 and record["prior"]["bulk_pa"] == 37_250.0
    assert record["prior"]["density_kg_m3"] == 920.0 and "adipose" in record["prior"]["provenance"]
    text = out.read_text()
    assert (
        text.replace(
            fat_material.ET.tostring(fat_material.mechanical_material(), encoding="unicode") + "\n",
            "",
        )
        == _TEMPLATE
    )
    assert record["settings_sha256"] and record["template_sha256"] != record["settings_sha256"]
    assert template.read_text() == _TEMPLATE


def test_a_template_with_its_own_fat_block_wins_and_nothing_is_written(tmp_path):
    from cardioforger.components.ct_mesh import fat_material

    template = tmp_path / "template.xml"
    template.write_text(
        _TEMPLATE.replace(
            "</Materials>", "<Mat_2001><Type>NeoHooke</Type></Mat_2001>\n</Materials>"
        )
    )
    out = tmp_path / "with-fat.xml"
    assert fat_material.with_declared_fat_material(template, out) is None
    assert not out.exists()


def test_the_pipeline_default_template_with_the_declared_prior_is_the_study_settings(tmp_path):
    import hashlib

    from cardioforger.components.ct_mesh import fat_material, pipeline

    if not pipeline.DEFAULT_SETTINGS.is_file():
        pytest.skip("default CT settings template not available")
    record = fat_material.with_declared_fat_material(pipeline.DEFAULT_SETTINGS, tmp_path / "s.xml")
    # sha256 of input/settings.xml of the fat runs (hand-pasted block of the earlier runs)
    assert (
        record["settings_sha256"]
        == "dfb69f7d2248ef13dce3f7697b93218599dcdcb2aff7d39abf0bb2a894a1400b"
    )
    assert (
        hashlib.sha256((tmp_path / "s.xml").read_bytes()).hexdigest() == record["settings_sha256"]
    )


def test_parallel_pad_reindexes_only_pad_and_preserves_assembled_mesh(tmp_path, heart, fat, pads):
    from cardioforger.components.ct_mesh import pad_parallel

    path = tmp_path / "pad.npz"
    without, under = pads
    pad_parallel.save(path, heart, pad.PadParameters(), without)
    restored = pad.build_pad(heart, geometry=path)
    np.testing.assert_array_equal(restored.mesh.cells, without.mesh.cells)
    with pytest.raises(ValueError, match="another heart"):
        pad.build_pad(heart, replace(pad.PadParameters(), thickness_m=0.02), geometry=path)
    result = pad.build_pad(fat, geometry=path)
    for name in ("nodes", "cells", "triangles", "surface_ids", "labels", "markers", "basis"):
        np.testing.assert_array_equal(getattr(result.mesh, name), getattr(under.mesh, name))
    assert result.record["fat"] == under.record["fat"]
    changed = replace(fat, nodes=fat.nodes.copy())
    changed.nodes[0, 0] += 0.001
    with pytest.raises(ValueError, match="another heart"):
        pad.build_pad(changed, geometry=path)
