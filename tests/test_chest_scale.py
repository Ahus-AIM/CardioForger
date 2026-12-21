"""The chest similarity scale: a scaled chest around an unscaled heart (CPU, synthetic asset)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from vessel_graph_support import GraphBuilder

from cardioforger.anatomy import chest_field as cf
from cardioforger.anatomy import chest_scale as cs
from cardioforger.anatomy import pose_fit as pf
from cardioforger.anatomy import vessel_body as vb
from cardioforger.anatomy.chest_asset import ChestAsset
from cardioforger.core.hashing import file_sha256

CPU = "cpu"
CHAMBERS = {
    "LV": [-45.0, 206.0, 393.0],
    "RV": [-9.0, 230.0, 397.0],
    "LA": [-12.0, 173.0, 421.0],
    "RA": [22.0, 201.0, 409.0],
}
LANDMARKS = {
    "ct_heart": {
        k: {"centroid_mm": v, "volume_ml": 50.0 + i} for i, (k, v) in enumerate(CHAMBERS.items())
    }
}
GRID = {"shape": [12, 11, 10], "spacing_mm": 2.0, "origin_mm": [-40.0, 170.0, 380.0]}
PLACEMENT = {"matrix": (1000.0 * np.eye(3)).tolist(), "offset_mm": [0.0, 200.0, 400.0]}


def _write_asset(tmp_path):
    rng = np.random.default_rng(3)
    directory = tmp_path / "asset"
    directory.mkdir()
    files = {}

    def save_npz(name, **arrays):
        np.savez(directory / name, **arrays)
        files[name] = None

    def write_json(name, doc):
        (directory / name).write_text(json.dumps(doc))
        files[name] = None

    shape = (7, 6, 5)

    def f16(*s):
        return rng.normal(size=s).astype(np.float16) * 10

    save_npz(
        "obstacles.npz",
        origin_mm=np.array([-10.0, 180.0, 390.0]),
        spacing_mm=np.float64(2.0),
        bone_sdf_mm=f16(*shape),
        fixed_sdf_mm=f16(*shape),
        obstacle_sdf_mm=f16(*shape),
        yielding_sdf_mm=f16(*shape),
    )
    save_npz(
        "ct_heart.npz",
        sdf_mm=f16(*shape),
        origin_mm=np.array([-20.0, 190.0, 395.0]),
        spacing_mm=np.float64(1.5),
    )
    save_npz(
        "us_prep.npz",
        bone_codes=np.array([27, 51], np.int32),
        bone_roots_mm=rng.normal(size=(2, 3)) * 30 + [0, 200, 400],
        bone_offsets=np.array([0, 4, 6]),
        bone_points_mm=(rng.normal(size=(6, 3)) * 30 + [0, 200, 400]).astype(np.float32),
        bone_covered=np.ones(6, bool),
        interface_points_mm=(rng.normal(size=(5, 3)) * 30 + [0, 200, 400]).astype(np.float32),
        guard_points_mm=(rng.normal(size=(5, 3)) * 30 + [0, 200, 400]).astype(np.float32),
        coverage_margin_mm=np.float64(32.8),
        source_crop_lo=np.array([1, 1, 1]),
        source_crop_shape=np.array([5, 5, 5]),
        air_distance_mm=f16(*shape),
        air_depth_q=rng.integers(0, 255, (12, 11, 10)).astype(np.uint8),
        surface_sdf_mm=f16(*shape),
        helper_codes=np.zeros(shape, np.uint16),
        stride=np.int64(2),
        lung_codes=np.array([63], np.int32),
        wall_codes=np.array([98], np.int32),
    )
    write_json("landmarks.json", LANDMARKS)
    write_json(
        "probe_windows.json",
        {
            "source": {},
            "shift": {"kind": "joint"},
            "poses": {
                "A4C": {
                    "origin": [-69.0, 279.0, 371.0],
                    "axis": [0.3, -0.9, 0.3],
                    "lateral": [-0.9, -0.3, 0.0],
                    "sector_deg": 90.0,
                    "depth_mm": 200.0,
                }
            },
        },
    )
    write_json("fat_pattern.json", {"source": "x", "total_ml": 66.0, "share": {"a": 1.0}})
    write_json("classes.json", {"classes": {"0": {"name": "Air"}}})
    write_json("us_map_reference.json", {"us_field": {}})
    # a graph with one tube and a port, and its body
    builder = GraphBuilder()
    nodes = builder.add(*cylinder_arguments())
    builder.port("aortic", nodes[0], [0, 0, 1], 3.0, 80.0)
    graph = builder.build()
    graph.save(directory / "graph")
    sdf = f16(6, 6, 6)
    body = vb.VesselBody("aorta", ("aorta",), sdf, [-5.0, 170.0, 380.0], 0.75, 5.0)
    vb.save_bodies({"aorta": body}, directory / "bodies", graph)
    for p in sorted((directory / "graph").iterdir()) + sorted((directory / "bodies").iterdir()):
        files[f"{p.parent.name}/{p.name}"] = None
    # the patient descriptor
    crop = (6, 6, 6)
    patient = {
        k: f16(*crop)
        for k in (
            "heart_env",
            "LA",
            "LV",
            "RA",
            "RV",
            "protected",
            "airway",
            "oesophagus",
            "aortic_station",
            "pulmonary_station",
            "yielding_distance",
        )
    }
    patient.update(
        rigid_distance=f16(*shape),
        ct_heart_sdf=f16(*shape),
        aortic_lumen=np.ones(crop, bool),
        pulmonary_lumen=np.zeros(crop, bool),
    )
    (directory / "patient").mkdir()
    np.savez(directory / "patient" / "patient.npz", **patient)
    meta = {
        "crop_origin_mm": [-20.0, 180.0, 385.0],
        "spacing_mm": 1.5,
        "shape": list(crop),
        "rigid_origin_mm": [-10.0, 180.0, 390.0],
        "rigid_spacing_mm": 0.995,
        "ct_heart_origin_mm": [-20.0, 190.0, 395.0],
        "ct_heart_spacing_mm": 1.5,
        "total_directory": "/nowhere",
        "ports": {
            "aortic": {
                "node": 0,
                "axis": [0.0, 0.0, 1.0],
                "station_mm": [0.0, 1.0, 2.0],
                "position_mm": [[0.0, 200.0, 400.0]] * 3,
                "tangent": [[0, 0, 1]] * 3,
                "radius_mm": [3.0, 3.0, 3.0],
                "vessel": "aorta",
            }
        },
    }
    (directory / "patient" / "patient.json").write_text(json.dumps(meta))
    # the chest field, pinned by path and content
    n = (12, 11, 10)
    field = cf.ChestField(
        rng.integers(0, 3, (*n, 2)).astype(np.uint8),
        rng.integers(1, 120, (*n, 2)).astype(np.uint8),
        np.array([0, 63, 98], np.uint16),
        np.array(GRID["origin_mm"]),
        GRID["spacing_mm"],
    )
    manifest_field = cf.save(field, tmp_path / "field")
    files = {
        name: file_sha256(directory / name)
        for name in files
        if (directory / name).stat().st_size <= 64 * 1024 * 1024
    }
    manifest = {
        "format": "chest-asset-v1",
        "grid": {**GRID, "order": "C"},
        "chest_field": {
            "directory": str(tmp_path / "field"),
            "manifest_sha256": file_sha256(tmp_path / "field" / "manifest.json"),
            "decoded_sha256": manifest_field["decoded_sha256"],
        },
        "placement": PLACEMENT,
        "roi": {"origin_mm": [-10.0, 180.0, 390.0], "shape": list(shape), "spacing_mm": 2.0},
        "ct_heart_bbox_mm": [[-20.0, 190.0, 395.0], [10.0, 210.0, 420.0]],
        "source_model_v1_grid": {**GRID},
        "vessel_bodies": {"graph_sha256": "x", "systems": {}},
        "fat_pattern": {},
        "files": files,
        "sizes": {name: (directory / name).stat().st_size for name in files},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


def cylinder_arguments():
    return ("aorta", "aorta", [[0.0, 200.0, 400.0 + z] for z in range(0, 10)], 3.0, 1.0)


@pytest.fixture()
def asset(tmp_path):
    return ChestAsset.load(_write_asset(tmp_path))


def _similarity(scale=1.1):
    return cs.given_similarity(scale, LANDMARKS)


# ------------------------------------------------------------------------------ the bounds
@pytest.mark.parametrize("bad", [0.799, 1.201, float("nan"), float("inf"), 0.0, -1.0])
def test_a_given_scale_outside_the_bounds_is_refused_by_name(bad):
    with pytest.raises(cs.ChestScaleOutOfBounds, match="outside the allowed range"):
        cs.check_chest_scale(bad)
    with pytest.raises(cs.ChestScaleOutOfBounds):
        cs.given_similarity(bad, LANDMARKS)


@pytest.mark.parametrize("ok", [cs.CHEST_SCALE_MIN, 1.0, 1.0 / 0.9, cs.CHEST_SCALE_MAX])
def test_the_bounds_and_values_between_are_allowed(ok):
    assert cs.check_chest_scale(ok) == ok
    assert cs.given_similarity(ok, LANDMARKS).rule == {"kind": "given", "used": ok}


def test_the_declared_bounds_are_the_owners_range():
    assert (cs.CHEST_SCALE_MIN, cs.CHEST_SCALE_MAX) == (0.80, 1.20)


def _heart_like(factor, rotation=None):
    rotation = np.eye(3) if rotation is None else rotation
    y = np.array([CHAMBERS[n] for n in cs.CHAMBERS])
    mean = y.mean(0)
    return {n: factor * rotation @ (c - mean) + [3.0, -4.0, 5.0] for n, c in CHAMBERS.items()}


def test_auto_matches_the_centroid_spread_and_is_independent_of_the_pose():
    rotation = Rotation.from_rotvec([0.4, -1.1, 2.3]).as_matrix()
    similarity = cs.auto_similarity(_heart_like(1.07, rotation), LANDMARKS)
    assert similarity.scale == pytest.approx(1.07, abs=1e-12)
    assert similarity.rule["raw_estimate"] == pytest.approx(1.07) and not similarity.rule["clamped"]
    assert similarity.rule["umeyama_scale"] == pytest.approx(1.07, abs=1e-9)


@pytest.mark.parametrize("factor, used", [(1.3, 1.20), (0.6, 0.80)])
def test_auto_limits_an_estimate_outside_the_bounds_and_records_both(factor, used):
    similarity = cs.auto_similarity(_heart_like(factor), LANDMARKS)
    assert similarity.scale == used
    rule = similarity.record()["rule"]
    assert rule["clamped"] is True and rule["used"] == used
    assert rule["raw_estimate"] == pytest.approx(factor, abs=1e-12)
    assert cs.NON_EQUIVALENCES and similarity.record()["non_equivalences"]


def test_the_similarity_centre_is_the_ct_heart_centre_and_a_record_round_trips():
    similarity = _similarity(1.05)
    expected = np.mean(list(CHAMBERS.values()), axis=0)
    np.testing.assert_allclose(similarity.centre_mm, expected)
    again = cs.Similarity.from_record(json.loads(json.dumps(similarity.record())))
    assert again.scale == similarity.scale and again.centre_mm == similarity.centre_mm
    with pytest.raises(ValueError, match="unsupported"):
        cs.Similarity.from_record({"format": "other"})


# ------------------------------------------------------------------------- the asset view
def test_an_unscaled_asset_is_untouched_and_a_chest_is_scaled_once(asset):
    arrays = asset.npz("obstacles.npz")
    assert asset.similarity is None and asset.npz("obstacles.npz") is arrays
    view = asset.with_chest_scale(_similarity())
    assert view.similarity is not None and asset.similarity is None
    assert view.directory == asset.directory
    with pytest.raises(ValueError, match="already scaled"):
        view.with_chest_scale(_similarity())
    assert asset.grid["spacing_mm"] == GRID["spacing_mm"]  # the unscaled manifest does not move


def test_the_chest_field_is_a_scaled_regular_grid_that_answers_the_same_classes(asset):
    sim = _similarity(1.11)
    view = asset.with_chest_scale(sim)
    base, scaled = asset.chest_field(), view.chest_field()
    assert scaled.shape == base.shape and np.array_equal(scaled.class_index, base.class_index)
    assert scaled.spacing_mm == pytest.approx(1.11 * base.spacing_mm)
    rng = np.random.default_rng(1)
    lo, hi = base.origin_mm, base.origin_mm + (np.array(base.shape) - 1) * base.spacing_mm
    points = rng.uniform(lo - 4, hi + 4, (4000, 3))
    np.testing.assert_array_equal(
        scaled.classify(sim.point(points), CPU), base.classify(points, CPU)
    )
    c1, w1 = base.leading(points, CPU)
    c2, w2 = scaled.leading(sim.point(points), CPU)
    np.testing.assert_array_equal(c1, c2)
    np.testing.assert_allclose(w1, w2, atol=1e-5)


def test_class_volumes_scale_with_the_cube_of_the_scale(asset):
    sim = _similarity(1.15)
    base, scaled = asset.chest_field(), asset.with_chest_scale(sim).chest_field()

    def class_ml(field):
        volume = field.code_volume()
        voxel = field.spacing_mm**3 / 1000.0
        return {int(c): float((volume == c).sum()) * voxel for c in np.unique(volume)}

    ml_base, ml_scaled = class_ml(base), class_ml(scaled)
    assert ml_base.keys() == ml_scaled.keys()
    for code, ml in ml_base.items():
        assert ml_scaled[code] == pytest.approx(ml * 1.15**3, rel=1e-12)


def test_obstacle_and_heart_fields_return_the_distance_times_s_at_the_scaled_point(asset):
    sim = _similarity(0.9)
    view = asset.with_chest_scale(sim)
    rng = np.random.default_rng(2)
    for file, key in (("obstacles.npz", "obstacle_sdf_mm"), ("ct_heart.npz", "sdf_mm")):
        a, b = asset.npz(file), view.npz(file)
        base = pf.SdfBox(a[key], a["origin_mm"], float(a["spacing_mm"]), CPU)
        scaled = pf.SdfBox(b[key], b["origin_mm"], float(b["spacing_mm"]), CPU)
        lo = a["origin_mm"]
        hi = lo + (np.array(a[key].shape) - 1) * float(a["spacing_mm"])
        pts = rng.uniform(lo, hi, (500, 3))
        expected = 0.9 * base(torch.as_tensor(pts)).numpy()
        got = scaled(torch.as_tensor(sim.point(pts))).numpy()
        np.testing.assert_allclose(got, expected, atol=2e-2 * max(1.0, abs(expected).max() / 10))


def test_points_and_lengths_of_the_prep_arrays_follow_the_similarity(asset):
    sim = _similarity(1.1)
    a, b = asset.npz("us_prep.npz"), asset.with_chest_scale(sim).npz("us_prep.npz")
    np.testing.assert_allclose(b["bone_points_mm"], sim.point(a["bone_points_mm"]), atol=1e-4)
    np.testing.assert_allclose(b["bone_roots_mm"], sim.point(a["bone_roots_mm"]))
    assert b["coverage_margin_mm"] == pytest.approx(1.1 * 32.8)
    assert b["air_depth_step_mm"] == pytest.approx(1.1 * 0.25)
    np.testing.assert_array_equal(b["air_depth_q"], a["air_depth_q"])  # voxel data are shared
    np.testing.assert_array_equal(b["bone_offsets"], a["bone_offsets"])
    assert "air_depth_step_mm" not in a  # the unscaled prep keeps the step constant


def test_graph_bodies_and_ports_are_scaled_and_stay_consistent(asset):
    sim = _similarity(1.12)
    view = asset.with_chest_scale(sim)
    g0, g1 = asset.vessel_graph(), view.vessel_graph()
    np.testing.assert_allclose(g1.position_mm, sim.point(g0.position_mm.astype(float)), atol=1e-3)
    np.testing.assert_allclose(g1.radius_mm, 1.12 * g0.radius_mm, rtol=1e-6)
    np.testing.assert_allclose(g1.wall_mm, 1.12 * g0.wall_mm, rtol=1e-6)
    assert g1.ports[0].radius_mm == pytest.approx(1.12 * 3.0)
    assert g1.ports[0].anchor_mm == pytest.approx(1.12 * 80.0)
    assert g1.ports[0].axis == g0.ports[0].axis
    b0 = vb.load_bodies(asset.directory / "bodies", g0).bodies["aorta"]
    set1 = view.vessel_bodies(g1)  # checked against the scaled graph
    b1 = set1.bodies["aorta"]
    assert b1.spacing_mm == pytest.approx(1.12 * 0.75) and b1.band_mm == pytest.approx(5.6)
    pts = np.random.default_rng(5).uniform([-4, 171, 381], [0, 174, 384], (50, 3))
    np.testing.assert_allclose(
        b1.distance(sim.point(pts)), 1.12 * b0.distance(pts), atol=0.02 * 1.12 * 10
    )
    assert set1.support == {}


def test_json_files_and_the_manifest_follow_the_similarity(asset):
    sim = _similarity(0.93)
    view = asset.with_chest_scale(sim)
    lm = view.json("landmarks.json")["ct_heart"]
    np.testing.assert_allclose(lm["LV"]["centroid_mm"], sim.point(np.array(CHAMBERS["LV"])))
    assert lm["LV"]["volume_ml"] == pytest.approx(50.0 * 0.93**3)
    pose = view.json("probe_windows.json")["poses"]["A4C"]
    assert pose["depth_mm"] == pytest.approx(0.93 * 200.0) and pose["axis"] == [0.3, -0.9, 0.3]
    assert view.fat_pattern()["total_ml"] == pytest.approx(66.0 * 0.93**3)
    assert view.grid["spacing_mm"] == pytest.approx(0.93 * 2.0)
    np.testing.assert_allclose(view.grid["origin_mm"], sim.point(np.array(GRID["origin_mm"])))
    a, b = view.placement  # the asset's own heart as a similarity of its placement
    a0, b0 = asset.placement
    probe = np.array([[0.01, -0.02, 0.03]])
    np.testing.assert_allclose(probe @ a.T + b, sim.point(probe @ a0.T + b0), atol=1e-9)
    assert view.manifest["chest_similarity"]["scale"] == 0.93


def test_the_patient_descriptor_is_scaled_by_its_own_rules(asset):
    sim = _similarity(1.1)
    meta = json.loads((asset.patient_directory() / "patient.json").read_text())
    with np.load(asset.patient_directory() / "patient.npz") as z:
        arrays = {k: z[k] for k in z.files}
    meta1, arrays1 = cs.scale_patient(meta, arrays, sim)
    assert meta1["spacing_mm"] == pytest.approx(1.65) and meta1["shape"] == meta["shape"]
    np.testing.assert_allclose(meta1["crop_origin_mm"], sim.point(np.array(meta["crop_origin_mm"])))
    np.testing.assert_allclose(meta1["ports"]["aortic"]["station_mm"], [0.0, 1.1, 2.2])
    assert meta1["ports"]["aortic"]["axis"] == [0.0, 0.0, 1.0]
    np.testing.assert_array_equal(arrays1["aortic_lumen"], arrays["aortic_lumen"])
    np.testing.assert_allclose(
        arrays1["LV"].astype(float), 1.1 * arrays["LV"].astype(float), rtol=2e-3, atol=1e-3
    )


def test_an_array_or_file_without_a_rule_is_refused_by_name(asset):
    sim = _similarity()
    with pytest.raises(ValueError, match=r"without a scaling rule: \['surprise'\]"):
        cs.scale_npz("obstacles.npz", {**asset.npz("obstacles.npz"), "surprise": np.zeros(2)}, sim)
    with pytest.raises(ValueError, match=r"no scaling rule for other\.npz"):
        cs.scale_npz("other.npz", {}, sim)
    with pytest.raises(ValueError, match=r"no scaling rule for other\.json"):
        cs.scale_json("other.json", {}, sim)
    with pytest.raises(ValueError, match=r"landmarks\.json has fields"):
        cs.scale_landmarks({"ct_heart": {}, "new": 1}, sim)


def test_an_asset_that_already_has_another_placement_cannot_be_scaled(asset):
    moved = asset.with_placement(np.eye(3), [0, 0, 0])
    with pytest.raises(ValueError, match="before giving it another placement"):
        moved.with_chest_scale(_similarity())


# ------------------------------------------------------------------ pose and equivalence
def _geometry(rng):
    positions = rng.normal(size=(40, 3)) * 0.03
    return SimpleNamespace(positions_m=positions, rigid_nodes=np.arange(30))


def test_the_nominal_placement_in_a_scaled_chest_is_rigid_and_keeps_the_centroid_image(asset):
    geometry = _geometry(np.random.default_rng(8))
    sim = _similarity(1.1)
    view = asset.with_chest_scale(sim)
    a, b = pf.scaled_nominal_placement(geometry, view)
    np.testing.assert_allclose(a, asset.placement[0])  # no scale in the heart's map
    centroid = geometry.positions_m[geometry.rigid_nodes].mean(0)
    a0, b0 = asset.placement
    np.testing.assert_allclose(centroid @ a.T + b, sim.point(centroid @ a0.T + b0), atol=1e-9)
    for got, want in zip(
        pf.scaled_nominal_placement(geometry, asset), asset.placement, strict=True
    ):
        np.testing.assert_array_equal(got, want)  # an unscaled asset: its own placement


def test_a_scaled_chest_around_the_heart_equals_the_scaled_heart_in_the_unscaled_chest(asset):
    """Heart scaled by h about its centroid in the unscaled chest (case A) and the unscaled heart in
    the chest scaled by 1/h (case B): the chest distances at the heart's points agree after the
    similarity, so every collision decision (distance below a clearance) is the same."""
    h = 0.9
    sim = _similarity(1.0 / h)
    view = asset.with_chest_scale(sim)
    rng = np.random.default_rng(11)
    heart_mm = rng.normal(size=(300, 3)) * 25 + [-10.0, 200.0, 400.0]  # unscaled heart, scene mm
    rotation = Rotation.from_rotvec([0.1, -0.2, 0.15]).as_matrix()
    shift = np.array([1.5, -2.0, 0.5])
    centroid = heart_mm.mean(0)
    # case B: rigid pose of the unscaled heart in the scaled chest
    in_b = (heart_mm - centroid) @ rotation.T + centroid + shift
    # case A: the same pose of the heart scaled by h about its centroid, in the unscaled chest,
    # which is the inverse similarity of case B
    in_a = sim.inverse_point(in_b)
    scaled_heart = centroid + h * (heart_mm - centroid)
    assert np.allclose(  # the two descriptions are one configuration up to the similarity
        np.linalg.norm(in_a - in_a.mean(0), axis=1), h * np.linalg.norm(heart_mm - centroid, axis=1)
    )
    assert scaled_heart.shape == in_a.shape
    a, b = asset.npz("obstacles.npz"), view.npz("obstacles.npz")
    key = "obstacle_sdf_mm"
    box_a = pf.SdfBox(a[key], a["origin_mm"], float(a["spacing_mm"]), CPU)
    box_b = pf.SdfBox(b[key], b["origin_mm"], float(b["spacing_mm"]), CPU)
    d_a = box_a(torch.as_tensor(in_a)).numpy()
    d_b = box_b(torch.as_tensor(in_b)).numpy()
    np.testing.assert_allclose(d_b, d_a / h, atol=0.05)
    clearance = 0.7  # a physical clearance: stricter or equal (in chest mm) in the scaled chest
    assert ((d_b < clearance) | (d_a / h >= clearance - 0.05)).all()


# --------------------------------------------------------------------- command and model
def _parse(*extra):
    import argparse

    from cardioforger.anatomy import fit as fit_module

    parser = argparse.ArgumentParser()
    fit_module.add_arguments(parser)
    return fit_module, parser.parse_args(
        ["--case", "c/mechanics", "--run", "r", "--output", "o", "--chest", "s0011", *extra]
    )


def test_the_command_takes_a_chest_scale_and_refuses_what_is_out_of_range_or_ambiguous(tmp_path):
    fit_module, args = _parse()
    assert args.chest_scale is None
    assert fit_module._chest_scale_argument(None) is None
    assert fit_module._chest_scale_argument("auto") == "auto"
    assert fit_module._chest_scale_argument("1.111") == 1.111
    with pytest.raises(cs.ChestScaleOutOfBounds):
        fit_module._chest_scale_argument("1.21")
    with pytest.raises(ValueError, match="number or 'auto'"):
        fit_module._chest_scale_argument("big")
    with pytest.raises(SystemExit):  # the heart is never scaled: there is no option for it
        _parse("--chest-scale", "1.1", "--scale", "0.9")
    _, args = _parse("--chest-scale", "1.1")
    inputs = fit_module.resolve_inputs(args)  # no scaled copy of the run is made
    assert "heart_scale" not in inputs and inputs["chest_scale"] == "1.1"


def test_a_model_document_without_chest_scale_loads_the_unscaled_chest():
    from cardioforger.anatomy.model_v2 import AnatomicalModelV2

    assert AnatomicalModelV2.chest_similarity(SimpleNamespace(document={})) is None
    record = _similarity(1.1).record()
    similarity = AnatomicalModelV2.chest_similarity(
        SimpleNamespace(document={"chest_scale": record})
    )
    assert similarity.scale == 1.1


def test_a_manifest_without_a_v1_model_scales_and_keeps_none(asset):
    """A chest built from its CT alone has no ``source_model_v1_grid``."""
    sim = _similarity(1.1)
    manifest = {k: v for k, v in asset.manifest.items() if k != "source_model_v1_grid"}
    scaled = cs.scale_manifest(manifest, sim)
    assert "source_model_v1_grid" not in scaled
    assert scaled["grid"]["spacing_mm"] == pytest.approx(1.1 * asset.manifest["grid"]["spacing_mm"])
    assert scaled["chest_similarity"]["scale"] == pytest.approx(1.1)
    with_v1 = cs.scale_manifest(asset.manifest, sim)
    assert with_v1["source_model_v1_grid"]["spacing_mm"] == pytest.approx(
        1.1 * asset.manifest["source_model_v1_grid"]["spacing_mm"]
    )
