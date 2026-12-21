"""Tricuspid chord-route fallback (native-wall-node-fallback-v1), its refusal record and the
report-only hinge-shape warning. Synthetic circular and elliptical hinges; no data package."""

import json

import numpy as np
import pytest

from cardioforger.core.hashing import file_sha256
from cardioforger.valves import right_valve_templates as templates
from cardioforger.valves import valve_geometry


def _hinge(radius=0.018, squash=1.0):
    def hinge(angles):
        angles = np.asarray(angles, float)
        return np.column_stack(
            (radius * np.cos(angles), radius * squash * np.sin(angles), np.zeros(len(angles)))
        )

    return hinge


def _template(radius=0.018, squash=1.0):
    mesh, info = templates.tricuspid_template(_hinge(radius, squash), refine=1)
    supports = np.array([[0.003, 0.004, 0.024], [-0.005, -0.003, 0.024], [0.015, -0.004, 0.022]])
    return mesh, info, supports


def _wall_pool(points):
    points = np.asarray(points, float)
    return lambda: (np.arange(len(points)) + 1000, points)


def _first_insertion(mesh, info):
    d = info["design"]
    grid = info["grids"][0]
    return int(grid[d["rows"] + d["band_rows"]][d["marginal_columns"][0]])


def _block(monkeypatch, vertex, mesh, info, starts):
    """Make every straight chord from one of ``starts`` to ``vertex`` cross a shell."""
    ends = [info["closed_vertices_m"][vertex], np.asarray(mesh.vertices)[vertex]]
    original = valve_geometry._segment_crosses_shell

    def crossing(start, end, triangles):
        if any(np.allclose(end, e) for e in ends) and any(np.allclose(start, s) for s in starts):
            return True
        return original(start, end, triangles)

    monkeypatch.setattr(valve_geometry, "_segment_crosses_shell", crossing)


def test_without_a_blocked_insertion_nothing_changes_and_no_fallback_is_recorded():
    mesh, info, supports = _template()
    plain = templates.tricuspid_chordae(mesh, dict(info), supports)
    info2 = dict(info)
    pooled = templates.tricuspid_chordae(
        mesh, info2, supports, wall_pool=_wall_pool([[0, 0, 0.03]])
    )
    for a, b in zip(plain, pooled, strict=False):
        if isinstance(a, np.ndarray):
            assert a.tobytes() == b.tobytes()
    assert info2["chord_route_fallback"] == []
    assert info2["chord_anchor_catalog"] is supports  # the regular catalog, not a copy


def test_fallback_takes_the_nearest_clear_wall_node_within_the_bound(monkeypatch):
    mesh, info, supports = _template()
    vertex = _first_insertion(mesh, info)
    _block(monkeypatch, vertex, mesh, info, supports)
    closed = info["closed_vertices_m"][vertex]
    bound = np.linalg.norm(supports - closed, axis=1).max()
    near = closed + np.array([0.0, 0.0, 0.8 * bound])
    nearer = closed + np.array([0.0, 0.0, 0.5 * bound])
    far = closed + np.array([0.0, 0.0, 1.5 * bound])  # beyond the bound: never taken
    pool = [far, near, nearer]
    result = templates.tricuspid_chordae(mesh, info, supports, wall_pool=_wall_pool(pool))
    strands, anchors, rest = result[:3]
    (record,) = info["chord_route_fallback"]
    assert record["rule"] == templates.TV_ROUTE_FALLBACK_RULE
    assert record["wall_node"] == 1002 and record["anchor_index"] == 3
    assert record["vertex"] == vertex and record["leaflet"] == 0 and record["kind"] == "marginal"
    assert record["distance_mm"] == pytest.approx(0.5 * bound * 1e3)
    assert record["bound_mm"] == pytest.approx(bound * 1e3)
    assert set(record["chord_normal_cosine"]) == {"closed", "reference"}
    assert [r["support"] for r in record["regular_supports_rejected"]] == sorted(
        range(3), key=lambda k: np.linalg.norm(supports[k] - closed)
    )
    catalog = info["chord_anchor_catalog"]
    assert len(catalog) == 4 and np.allclose(catalog[3], nearer)
    assert (anchors == 3).sum() == record["strands"] > 0
    expected_rest = np.linalg.norm(info["closed_vertices_m"][strands] - catalog[anchors], axis=1)
    np.testing.assert_allclose(rest, expected_rest + info["design"]["chord_slack_m"])
    assert info["chord_extra_wall_nodes"].tolist() == [1002]


def test_two_insertions_sharing_a_wall_node_use_one_extra_anchor(monkeypatch):
    mesh, info, supports = _template()
    vertex = _first_insertion(mesh, info)
    _block(monkeypatch, vertex, mesh, info, supports)
    closed = info["closed_vertices_m"][vertex]
    pool = [closed + np.array([0.0, 0.0, 0.01])]
    templates.tricuspid_chordae(mesh, info, supports, wall_pool=_wall_pool(pool))
    assert len(info["chord_anchor_catalog"]) == 4


def test_refusal_is_named_and_carries_its_record(monkeypatch):
    mesh, info, supports = _template()
    vertex = _first_insertion(mesh, info)
    _block(monkeypatch, vertex, mesh, info, supports)
    closed = info["closed_vertices_m"][vertex]
    bound = np.linalg.norm(supports - closed, axis=1).max()
    pool = [closed + np.array([0.0, 0.0, 1.5 * bound])]  # only a node beyond the bound
    with pytest.raises(templates.TricuspidChordRouteError) as caught:
        templates.tricuspid_chordae(mesh, info, supports, wall_pool=_wall_pool(pool))
    error = caught.value
    assert isinstance(error, ValueError) and error.gate == "tricuspid_chord_route"
    assert f"insertion {vertex}" in str(error)
    numbers = error.numbers
    assert numbers["vertex"] == vertex and numbers["wall_pool_nodes"] == 1
    assert numbers["wall_nodes_within_bound"] == 0
    assert numbers["rule"] == templates.TV_ROUTE_FALLBACK_RULE
    assert len(numbers["regular_supports"]) == 3
    json.dumps(numbers)  # a plain record


def test_refusal_without_any_wall_pool(monkeypatch):
    mesh, info, supports = _template()
    vertex = _first_insertion(mesh, info)
    _block(monkeypatch, vertex, mesh, info, supports)
    with pytest.raises(templates.TricuspidChordRouteError) as caught:
        templates.tricuspid_chordae(mesh, info, supports)
    assert caught.value.numbers["wall_pool_nodes"] == 0


def test_hinge_shape_reports_the_radii_and_names_an_outlier_without_acting():
    circle_mesh, circle_info, _ = _template(0.018, 1.0)
    shape = templates.tricuspid_hinge_shape(circle_mesh, circle_info)
    assert shape["plan_radius_mm"]["min_over_max"] == pytest.approx(1.0, abs=1e-6)
    assert shape["warnings"] == []
    assert set(shape["free_edge_reference_plan_radius_mm"]) == set(templates.TRICUSPID_LEAFLETS)
    flat_mesh, flat_info, _ = _template(0.018, 0.4)
    flat = templates.tricuspid_hinge_shape(flat_mesh, flat_info)
    assert flat["plan_radius_mm"]["min_over_max"] < templates.TV_HINGE_SHAPE_WARNING
    assert flat["warnings"] == [templates.TV_HINGE_SHAPE_GATE]
    assert flat["warning_threshold_min_over_max"] == 0.54
    json.dumps(flat)


def test_hinge_shape_of_a_hinge_curve():
    shape = templates.hinge_shape({"smooth": _hinge(0.02, 0.5)})
    stats = shape["plan_radius_mm"]
    assert stats["max"] == pytest.approx(20.0, abs=1e-6)
    assert stats["min"] == pytest.approx(10.0, abs=0.1)
    assert stats["min_over_max"] == pytest.approx(0.5, abs=0.01)


def test_the_valves_stage_writes_a_refusal_receipt_for_a_chord_route_error(tmp_path, monkeypatch):
    from cardioforger.components.ct_mesh import valves
    from cardioforger.core import right_valves_prepare

    case_dir = tmp_path / "case-dir"
    (case_dir / "case").mkdir(parents=True)
    for name in ("case.npz", "case.json"):
        (case_dir / "case" / name).write_bytes(b"x")

    def refuse(*args, **kwargs):
        raise templates.TricuspidChordRouteError(967, {"leaflet": 2, "bound_mm": 20.3})

    monkeypatch.setattr(right_valves_prepare, "prepare_right_valves", refuse)
    output = tmp_path / "out"
    with pytest.raises(templates.TricuspidChordRouteError):
        valves.prepare(case_dir, output)
    receipt = json.loads((output / valves.RECEIPT).read_text())
    refusal = receipt["refusal"]
    assert refusal["gate"] == "tricuspid_chord_route" and refusal["vertex"] == 967
    assert refusal["bound_mm"] == 20.3 and "insertion 967" in refusal["error"]


# ----------------------------------------------------------------- the papillary-depth ladder


def _valves_dir(tmp_path):
    from cardioforger.components.ct_mesh import valves

    directory = tmp_path / "valves"
    (directory / "ring-valves").mkdir(parents=True)
    areas = {"mitral": 803.0, "tricuspid": 1104.0, "aortic": 440.0, "pulmonary": 486.0}
    for name in valves.VALVES:
        np.savez(
            directory / "ring-valves" / f"{name}.npz", disk_area_m2=np.float64(areas[name] * 1e-6)
        )
    return directory


def test_the_ladder_levels_are_a_named_constant_and_the_default_comes_first():
    from cardioforger.components.ct_mesh import valves

    assert valves.TRICUSPID_DEPTH_LADDER == (0.45, 0.60, 0.75)
    assert valves.TRICUSPID_DEPTH_LADDER[0] == valves.TRICUSPID_DEPTH


def test_scaled_adjustment_lists_the_levels_only_when_asked_and_keeps_the_default_design(tmp_path):
    from cardioforger.components.ct_mesh import valves

    directory = _valves_dir(tmp_path)
    plain = valves.scaled_adjustment(directory)
    laddered = valves.scaled_adjustment(directory, tricuspid_depth_ladder=True)
    assert "depth_ladder" not in plain["tricuspid"]
    ladder = laddered["tricuspid"].pop("depth_ladder")
    assert laddered == plain  # everything else, the default design included, is unchanged
    assert ladder["version"] == valves.TRICUSPID_DEPTH_LADDER_VERSION
    assert [level["depth_factor"] for level in ladder["levels"]] == [0.45, 0.60, 0.75]
    assert ladder["levels"][0]["design"] == plain["tricuspid"]["design"]
    base = plain["tricuspid"]["design"]["papillary_depth_m"] / 0.45
    for level in ladder["levels"]:
        assert level["design"]["papillary_depth_m"] == pytest.approx(base * level["depth_factor"])
        assert level["design"]["belly_m"] == plain["tricuspid"]["design"]["belly_m"]


def _shell_stub(monkeypatch, refused_factors, fallback_used=0):
    """``prepare_right_valves`` that refuses the depth levels in ``refused_factors``."""
    from cardioforger.core import right_valves_prepare

    calls = []

    def stub(data, output, *, tricuspid_design=None, **kwargs):
        factor = round(tricuspid_design["papillary_depth_m"] / 0.02, 2)
        calls.append(factor)
        output.mkdir(parents=True, exist_ok=False)  # as the real one: a leftover would break
        if factor in refused_factors:
            raise templates.TricuspidChordRouteError(967, {"leaflet": 2, "bound_mm": 17.6})
        return {
            "warnings": [],
            "hinge_shape": {},
            "tricuspid": {"chordae": {"route_fallback": {"used": fallback_used, "chords": []}}},
        }

    monkeypatch.setattr(right_valves_prepare, "prepare_right_valves", stub)
    return calls


def _adjust():
    levels = [
        {"depth_factor": f, "design": {"papillary_depth_m": 0.02 * f}} for f in (0.45, 0.6, 0.75)
    ]
    return {"tricuspid": {"design": levels[0]["design"], "depth_ladder": {"levels": levels}}}


def test_the_default_level_that_routes_takes_todays_path(tmp_path, monkeypatch):
    from cardioforger.components.ct_mesh import valves

    calls = _shell_stub(monkeypatch, refused_factors=())
    _manifest, depth, tried = valves.prepare_shells(tmp_path, tmp_path / "out", _adjust(), None)
    assert calls == [0.45] and depth["level_taken"] == 0.45 and depth["relaxed"] is False
    assert [t["reason"] for t in tried] == [None]


def test_a_refused_level_moves_to_the_next_and_leaves_its_record(tmp_path, monkeypatch):
    from cardioforger.components.ct_mesh import valves

    calls = _shell_stub(monkeypatch, refused_factors=(0.45,))
    _, depth, tried = valves.prepare_shells(tmp_path, tmp_path / "out", _adjust(), None)
    assert calls == [0.45, 0.6]
    assert depth["level_taken"] == 0.6 and depth["relaxed"] is True
    assert depth["papillary_depth_mm"] == pytest.approx(12.0)
    assert tried[0]["depth_factor"] == 0.45 and "insertion 967" in tried[0]["reason"]
    assert tried[0]["refusal"]["bound_mm"] == 17.6 and tried[1]["reason"] is None
    assert (tmp_path / "out").exists()


def test_when_no_level_routes_the_named_refusal_has_every_levels_record(tmp_path, monkeypatch):
    from cardioforger.components.ct_mesh import valves

    calls = _shell_stub(monkeypatch, refused_factors=(0.45, 0.6, 0.75))
    with pytest.raises(templates.TricuspidChordRouteError):
        valves.prepare_shells(tmp_path, tmp_path / "out", _adjust(), None)
    assert calls == [0.45, 0.6, 0.75]
    refusal = json.loads((tmp_path / "out" / valves.RECEIPT).read_text())["refusal"]
    assert refusal["gate"] == "tricuspid_chord_route"
    assert [t["depth_factor"] for t in refusal["depth_levels"]] == [0.45, 0.6, 0.75]
    assert all(t["reason"] for t in refusal["depth_levels"])


def test_without_a_ladder_a_refusal_is_the_single_level_refusal(tmp_path, monkeypatch):
    from cardioforger.components.ct_mesh import valves

    calls = _shell_stub(monkeypatch, refused_factors=(0.45,))
    adjust = {"tricuspid": {"design": {"papillary_depth_m": 0.02 * 0.45}}}  # an explicit depth
    with pytest.raises(templates.TricuspidChordRouteError):
        valves.prepare_shells(tmp_path, tmp_path / "out", adjust, None)
    assert calls == [0.45]


def test_a_valve_needing_more_than_two_fallback_chords_refuses(monkeypatch):
    mesh, info, supports = _template()
    d = info["design"]
    grid = info["grids"][0]
    free = grid[d["rows"] + d["band_rows"]]
    vertices = [int(free[c]) for c in d["marginal_columns"][:3]]
    for vertex in vertices:
        _block(monkeypatch, vertex, mesh, info, supports)
    closed = info["closed_vertices_m"]
    bound = max(np.linalg.norm(supports - closed[v], axis=1).max() for v in vertices)
    pool = [closed[v] + np.array([0.0, 0.0, 0.3 * bound]) for v in vertices]
    with pytest.raises(templates.TricuspidChordRouteError) as caught:
        templates.tricuspid_chordae(mesh, info, supports, wall_pool=_wall_pool(pool))
    numbers = caught.value.numbers
    assert "more than 2 chords need the fallback" in numbers["reason"]
    assert len(numbers["fallback_chords_so_far"]) == 2
    # two are within the limit
    monkeypatch.undo()
    mesh, info, supports = _template()
    for vertex in vertices[:2]:
        _block(monkeypatch, vertex, mesh, info, supports)
    templates.tricuspid_chordae(mesh, info, supports, wall_pool=_wall_pool(pool))
    assert len(info["chord_route_fallback"]) == 2


def test_the_stage_check_reports_the_depth_level_and_the_warnings(tmp_path):
    from cardioforger.components.ct_mesh import whole_model

    case = tmp_path / "case"
    (case / "case").mkdir(parents=True)
    (case / "case/case.npz").write_bytes(b"case")
    valves = tmp_path / "valves"
    valves.mkdir()
    receipt = {"case_npz_sha256": file_sha256(case / "case/case.npz")}
    assert whole_model.check_valves_on_stiffened(valves_with(valves, receipt), case) == {
        "case_npz_sha256": receipt["case_npz_sha256"]
    }
    receipt["right_valve_records"] = {
        "tricuspid_depth": {
            "level_taken": 0.6,
            "papillary_depth_mm": 15.4,
            "levels": [
                {"depth_factor": 0.45, "reason": "x"},
                {"depth_factor": 0.6, "reason": None},
            ],
        },
        "tricuspid_chord_route_fallback": {"used": 1},
        "warnings": ["tricuspid_depth_relaxed"],
    }
    checks = whole_model.check_valves_on_stiffened(valves_with(valves, receipt), case)
    assert checks["tricuspid"] == {
        "depth_level_taken": 0.6,
        "papillary_depth_mm": 15.4,
        "depth_levels_refused": [0.45],
        "fallback_chords": 1,
        "warnings": ["tricuspid_depth_relaxed"],
    }


def valves_with(directory, receipt):
    (directory / "ct-valves.json").write_text(json.dumps(receipt))
    return directory
