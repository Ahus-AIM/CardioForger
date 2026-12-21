import numpy as np

from cardioforger.components.ct_mesh.labels import Canon
from cardioforger.components.ct_mesh.native_cuff_sections import propose_cuffs
from cardioforger.core.hashing import file_sha256


def _target(cut_centre, origin):
    return {
        "origin_ras_mm": origin,
        "cuts": [
            {
                "name": "pulmonary_artery",
                "centre_mm": cut_centre,
                "normal": [0, 0, 1],
                "lumen_radius_mm": 4,
            },
        ],
        "orifices": {"pulmonary": {"centre": [0, 0, 10], "normal": [0, 0, 1]}},
    }


def test_truncated_artery_uses_inboard_window_on_flipped_native_grid():
    x, y, z = np.ogrid[:41, :41, :41]
    labels = np.zeros((41, 41, 41), dtype=np.uint8)
    tube = (x - 20) ** 2 + (y - 20) ** 2 <= 16
    labels[tube & (z < 10)] = Canon.RV
    labels[tube & (z >= 10)] = Canon.PA
    affine = np.diag([-1.0, 1, 1, 1])
    affine[:3, 3] = [55, -37, 13]
    origin = [35, -17, 13]

    proposal = propose_cuffs(labels, affine, _target([0, 0, 40], origin))["cuffs"][0]

    assert proposal["status"] == "source_supported"
    cuff = proposal["candidate"]
    assert cuff["offset_mm"] == -6.5
    assert cuff["scan_margin_mm"] == 5.0
    np.testing.assert_allclose(cuff["centre_ras_mm"], [35, -17, 46.5], atol=0.15)


def test_lumen_without_rv_contact_cannot_define_pulmonary_cuff():
    labels = np.zeros((40, 40, 40), dtype=np.uint8)
    labels[12:20, 12:20, 1:10] = Canon.RV
    labels[12:20, 12:20, 11:39] = Canon.PA

    proposal = propose_cuffs(labels, np.eye(4), _target([15, 15, 30], [0, 0, 0]))["cuffs"][0]

    assert proposal["status"] == "no_chamber_connected_native_lumen"
    assert "candidate" not in proposal


def test_plan_identity_and_morph_anchors(tmp_path):
    import json

    import pytest

    from cardioforger.components.ct_mesh.morph_target import Target
    from cardioforger.components.ct_mesh.morph_topology import target_cuts
    from cardioforger.components.ct_mesh.morph_vessels import PlanConfig, list_mouths
    from cardioforger.components.ct_mesh.native_cuff_sections import SCHEMA, load_cuff_plan
    from cardioforger.components.ct_mesh.walls import CH_PA

    names = [
        "aorta",
        "pulmonary_artery",
        *(["pulmonary_vein"] * 4),
        "superior_vena_cava",
        "inferior_vena_cava",
    ]
    stock = {"cuts": [_target([2, 2, 2], [0, 0, 0])["cuts"][0] | {"name": name} for name in names]}
    stock["cuts"].append(stock["cuts"][0] | {"name": "border_z+"})
    labels = tmp_path / "canonical.nii.gz"
    target_path = tmp_path / "target.json"
    arrays_path = tmp_path / "target.npz"
    plan_path = tmp_path / "cuffs.json"
    labels.write_bytes(b"native fixture")
    target_path.write_text(json.dumps(stock))
    arrays_path.write_bytes(b"target fixture")
    candidate = {"centre_ras_mm": [13, 24, 35], "normal_ras": [1, 0, 0], "area_mm2": 16 * np.pi}
    cuff_plan = {
        "schema": SCHEMA,
        "native_labels_sha256": file_sha256(labels),
        "target_sha256": file_sha256(target_path),
        "target_arrays_sha256": file_sha256(arrays_path),
        "cuffs": [
            {
                "cut_index": i,
                "structure": name,
                "status": "source_supported",
                "candidate": candidate,
            }
            for i, name in enumerate(names)
        ],
    }
    plan_path.write_text(json.dumps(cuff_plan))
    grid = np.full((5, 5, 5), CH_PA, dtype=np.uint8)
    target = Target("mock", stock, grid, grid, grid, grid, np.array([10, 20, 30]), 1.0)
    assert target_cuts(target)[-1]["pool"] == "PA"
    target.meta["native_cuff_anchors"] = load_cuff_plan(tmp_path, plan_path, labels, stock)

    cuts = target_cuts(target)
    assert cuts[1]["index"] == 1
    np.testing.assert_allclose(cuts[1]["centre_mm"], [-13, -24, 35])
    np.testing.assert_allclose(cuts[1]["normal"], [-1, 0, 0])
    assert cuts[1]["radius_mm"] == pytest.approx(4.0)
    assert cuts[-1]["pool"] == "none"
    mouths, _, _ = list_mouths(target, PlanConfig())
    assert mouths[0].radius == pytest.approx(4.0)

    cuff_plan["cuffs"][1]["status"] = "no_complete_isolated_window"
    plan_path.write_text(json.dumps(cuff_plan))
    with pytest.raises(ValueError, match="native cuff fitting refused at 1"):
        load_cuff_plan(tmp_path, plan_path, labels, stock)

    arrays_path.write_bytes(b"other arrays")
    with pytest.raises(ValueError, match="target_arrays_sha256"):
        load_cuff_plan(tmp_path, plan_path, labels, stock)


def test_adjacent_same_class_lumen_blocks_cuff_when_wall_clearance_is_small():
    x, y, z = np.ogrid[:45, :45, :45]
    labels = np.zeros((45, 45, 45), dtype=np.uint8)
    tube = (x - 15) ** 2 + (y - 20) ** 2 <= 4**2
    neighbour = (x - 25) ** 2 + (y - 20) ** 2 <= 4**2
    labels[tube & (z < 8)] = Canon.LV
    labels[tube & (z >= 8)] = Canon.AORTA
    # The scan shows another aortic cross-section within the cuff-wall corridor.
    labels[neighbour & (z >= 8)] = Canon.AORTA
    target = _target([15, 20, 30], [0, 0, 0])
    target["cuts"][0]["name"] = "aorta"

    proposal = propose_cuffs(labels, np.eye(4), target)["cuffs"][0]

    assert proposal["status"] == "no_complete_isolated_window"
    assert proposal["candidate"] is None


def test_fitted_outlet_requires_native_lumen_at_the_actual_plane():
    from cardioforger.components.ct_mesh.native_cuff_sections import fitted_outlet_windows

    labels = np.zeros((48, 48, 48), dtype=np.uint8)
    x, y, z = np.indices(labels.shape)
    tube = (x - 24) ** 2 + (y - 24) ** 2 <= 6**2
    labels[tube & (z < 10)] = Canon.RV
    labels[tube & (z >= 10)] = Canon.PA
    port = {
        "target_cut_index": 0,
        "target_cut_name": "pulmonary_artery",
        "source_support": "matched_named_target_cut",
        "centre_lps_mm": [-24.0, -24.0, 24.0],
        "normal_lps": [0.0, 0.0, 1.0],
        "area_mm2": 110.0,
    }
    data = fitted_outlet_windows(
        labels,
        np.eye(4),
        {
            "in_scan": port,
            "near_border": {**port, "centre_lps_mm": [-24.0, -24.0, 45.0]},
            "unmatched": {**port, "source_support": "template_only_or_unnamed_cut"},
        },
    )["outlets"]

    assert data["in_scan"]["status"] == "source_supported"
    assert data["in_scan"]["window"]["offset_mm"] == 0.0
    assert data["near_border"]["status"] == "no_complete_isolated_window_at_fitted_cap"
    assert data["unmatched"]["status"] == "missing_named_target_cut"


def test_pulmonary_outlet_does_not_use_appendage_as_chamber_contact():
    from cardioforger.components.ct_mesh.native_cuff_sections import fitted_outlet_windows

    labels = np.zeros((48, 48, 48), dtype=np.uint8)
    x, y, z = np.indices(labels.shape)
    tube = (x - 24) ** 2 + (y - 24) ** 2 <= 6**2
    labels[tube & (z < 10)] = Canon.LAA
    labels[tube & (z >= 10)] = Canon.PV
    port = {
        "target_cut_index": 2,
        "target_cut_name": "pulmonary_vein",
        "source_support": "matched_named_target_cut",
        "centre_lps_mm": [-24.0, -24.0, 24.0],
        "normal_lps": [0.0, 0.0, 1.0],
        "area_mm2": 110.0,
    }

    support = fitted_outlet_windows(labels, np.eye(4), {"PV1": port})["outlets"]["PV1"]
    assert support["status"] == "no_chamber_connected_native_lumen"
    labels[tube & (z < 10)] = Canon.LA
    support = fitted_outlet_windows(labels, np.eye(4), {"PV1": port})["outlets"]["PV1"]
    assert support["status"] == "source_supported"


def test_supported_extension_root_cannot_qualify_a_pressure_cap():
    from cardioforger.components.ct_mesh.native_cuff_sections import fitted_outlet_windows

    labels = np.zeros((48, 48, 48), dtype=np.uint8)
    x, y, z = np.indices(labels.shape)
    tube = (x - 24) ** 2 + (y - 24) ** 2 <= 6**2
    labels[tube & (z < 10)] = Canon.RV
    labels[tube & (z >= 10)] = Canon.PA
    port = {
        "target_cut_index": 1,
        "target_cut_name": "pulmonary_artery",
        "source_support": "matched_named_target_cut",
        "centre_lps_mm": [-24.0, -24.0, 45.0],
        "normal_lps": [0.0, 0.0, 1.0],
        "area_mm2": 110.0,
    }
    ring = np.array([[-30, -24, 24], [-18, -24, 24], [-24, -30, 24], [-24, -18, 24]])
    data = fitted_outlet_windows(
        labels, np.eye(4), {"PA": port, "bad": port}, junctions_lps_mm={"PA": ring, "bad": ring[:2]}
    )
    assert data["outlets"]["PA"]["status"] == "no_complete_isolated_window_at_fitted_cap"
    root = data["extension_root_diagnostics"]["PA"]
    assert root["window"]["frame"] == "extension_root"
    assert root["distance_to_pressure_cap_mm"] == 21
    assert data["extension_root_diagnostics"]["bad"]["status"] == "invalid_junction_plane"


def test_disk_review_respects_area_affine_scaling_and_unknown_support():
    from types import SimpleNamespace

    from cardioforger.components.ct_mesh.native_cuff_sections import disk_attenuation

    ct = SimpleNamespace(
        data=np.zeros((10, 6, 4), np.int16),
        affine_source="sform",
        affine=np.diag([2.0, 1.0, 1.0, 1.0]),
        header={"scl_slope": 2.0, "scl_inter": -500.0},
    )
    ct.data[4:] = 300
    # LPS coordinates. The bright triangle has three times the area of the dark one.
    faces = np.array(
        [[[-2, -1, 1], [-3, -1, 1], [-2, -2, 1]], [[-10, -1, 1], [-13, -1, 1], [-10, -2, 1]]], float
    )
    report = disk_attenuation(ct, faces)
    assert report["status"] == "measured" and report["area_mm2"] == 2.0
    assert report["fraction_below_-300_hu"] == report["fraction_below_0_hu"] == 0.25
    faces[0, :, 2] = -1
    partial = disk_attenuation(ct, faces)
    assert partial["status"] == "incomplete_coverage"
    assert partial["sampled_fraction"] == 0.75 and "fraction_below_0_hu" not in partial
    assert disk_attenuation(ct, [])["status"] == "missing_disk"
    ct.affine_source = "pixdim"
    assert disk_attenuation(ct, faces)["status"] == "unknown_orientation"


def test_preflight_rejects_wrong_segmentation_and_preserves_blocked_plan(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import pytest

    from cardioforger.components.ct_mesh import native_cuff_sections as n
    from cardioforger.core.hashing import file_sha256

    labels = tmp_path / "labels.nii.gz"
    target = tmp_path / "target.json"
    plan = tmp_path / "plan.json"
    labels.write_bytes(b"refined")
    target.with_suffix(".npz").write_bytes(b"test array identity")
    meta = dict(
        coverage=dict(rejected=True),
        files=dict(segmentation=dict(sha256=file_sha256(labels))),
        cuts=[
            dict(name=name)
            for name in n.STRUCTURES
            for _ in range(4 if name == "pulmonary_vein" else 1)
        ],
    )
    target.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="coverage"):
        n.preflight(labels, target, plan)
    meta["coverage"]["rejected"] = False
    target.write_text(json.dumps(meta))
    labels.write_bytes(b"baseline")
    with pytest.raises(ValueError, match="segmentation"):
        n.preflight(labels, target, plan)
    assert not plan.exists()
    labels.write_bytes(b"refined")
    monkeypatch.setattr(
        n,
        "read_nifti",
        lambda _: SimpleNamespace(data=np.zeros((5, 5, 5), np.uint8), affine=np.eye(4)),
    )
    meta.update(origin_ras_mm=[0, 0, 0])
    target.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="no_chamber_connected_native_lumen"):
        n.preflight(labels, target, plan)
    blocked = plan.read_bytes()
    assert len(json.loads(blocked)["cuffs"]) == 8
    with pytest.raises(FileExistsError, match="fresh"):
        n.preflight(labels, target, plan)
    assert plan.read_bytes() == blocked
