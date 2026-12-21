from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.components.ct_mesh import raw_ct_geometry as geometry


def test_arterial_outlets_keep_the_native_fit_cut_identity():
    target = SimpleNamespace(meta={"cuts": [{"name": "aorta"}, {"name": "border_superior"}]})
    report = {
        "topology": {"matches": {"AO_outlet": {"cut_index": 0}, "PA_outlet": {"cut_index": 1}}}
    }
    outlets = {"AO": {}, "PA": {}}

    assert geometry._source_support(outlets, report, target) == ["PA"]
    assert outlets["AO"]["source_support"] == "matched_named_target_cut"
    assert outlets["AO"]["target_cut_index"] == 0
    assert outlets["PA"]["source_support"] == "template_only_or_unnamed_cut"


def test_pulmonary_assignment_carries_exact_count_changes_for_refusal():
    vessels = {
        "PV1": {"target_cut_members": [0, 1]},
        "PV2": {"target_cut_members": [2]},
        "PV3": {"target_cut_members": [2]},
        "PV4": {},
    }
    report = {"vessel_plan": {"unrepresented": [{"cut_index": 3}]}}

    assert geometry._unresolved_vein_topology(vessels, report) == {
        "combined_openings": ["PV1"],
        "split_openings": [["PV2", "PV3"]],
        "unrepresented": [{"cut_index": 3}],
    }


def test_attachment_patency_requires_each_named_vessel_and_valve_path():
    vessels = {"AO": {"target_cut_index": 0}, "IVC": {"target_cut_index": 1}}
    valves = {name: {} for name in ("mitral", "tricuspid", "aortic", "pulmonary")}
    report = {
        "audit": {
            "openings": [{"index": 0, "min_ratio": 1.0}, {"index": 1, "min_ratio": None}],
            "patency": [
                {"name": name, "min_ratio": 1.0}
                for name in (
                    "mitral_orifice",
                    "tricuspid_orifice",
                    "aortic_LV_outflow",
                    "aortic_root",
                    "pulmonary_root",
                )
            ],
        }
    }

    issues = geometry._attachment_patency(vessels, valves, report)

    assert set(issues) == {"IVC", "pulmonary"}
    assert issues["IVC"]["minimum_open_fraction"] is None
    assert valves["pulmonary"]["path_open_fractions"]["pulmonary_RV_outflow"] is None
    assert valves["aortic"]["patency"]["minimum_open_fraction"] == 1.0


def test_native_cuff_refusal_retains_the_input_and_plan_identities(tmp_path, monkeypatch):
    import json

    from cardioforger.components.ct_mesh import native_cuff_sections

    files = {}
    for key in (*geometry.FRONTEND_KEYS, "native_labels"):
        files[key] = tmp_path / key
        files[key].write_text(key)
    assets = dict.fromkeys(geometry.ASSET_KEYS, files["target_npz"])
    target = SimpleNamespace(
        case="opaque",
        origin=[0, 0, 0],
        h=1,
        meta={"schema": "test", "coverage": {"rejected": False}},
    )
    files["target_json"].write_text(json.dumps(target.meta))
    monkeypatch.setattr(geometry.morph_target.Target, "load_files", lambda *_: target)

    def write_plan(native_labels, target_path, output, *, target_arrays):
        assert (native_labels, target_path, target_arrays) == (
            files["native_labels"],
            files["target_json"],
            files["target_npz"],
        )
        output.write_text('{"schema":"unsupported"}')

    monkeypatch.setattr(native_cuff_sections, "run", write_plan)
    out = tmp_path / "fit"
    receipt = geometry.stage_candidate(files, assets, "cpu", out, native_cuffs=True)

    assert receipt == json.loads((out / "geometry.json").read_text())
    assert receipt["status"] == "withheld"
    assert receipt["refused_gates"] == {"native_cuff_plan": "unsupported native cuff plan schema"}
    assert receipt["native_cuff_plan"] == geometry._identity(out / "native-cuffs.json")
    assert receipt["source_assets"]["native_labels"] == geometry._identity(files["native_labels"])
    assert not (out / "mesh.npz").exists()


def test_raw_ct_run_requires_native_support_independently_of_cuff_anchoring(tmp_path, monkeypatch):
    def stage_candidate(
        files,
        assets,
        device,
        output_dir,
        *,
        native_cuffs,
        require_native_support,
        native_ct,
        template,
        fit,
    ):
        assert (template, fit) == ("universal", None)
        assert files == {"native_labels": tmp_path / "canonical.nii.gz"}
        assert require_native_support is True
        assert native_ct == run_args.ct
        assert native_cuffs is run_args.config.get("native_cuffs", False)
        return {"status": "verified"}

    monkeypatch.setattr(geometry, "stage_candidate", stage_candidate)
    run_args = SimpleNamespace(
        ct=tmp_path / "ct.nii.gz",
        upstream={"frontend": {"native_labels": tmp_path / "canonical.nii.gz"}},
        assets={},
        device="cpu",
        config={},
    )
    baseline = geometry.run(run_args, tmp_path)
    assert baseline["native_outlet_evidence"] == tmp_path / "fitted-native-lumen.json"
    assert "native_cuff_plan" not in baseline

    run_args.config["native_cuffs"] = True
    anchored = geometry.run(run_args, tmp_path)
    assert anchored["native_outlet_evidence"] == baseline["native_outlet_evidence"]
    assert anchored["native_cuff_plan"] == tmp_path / "native-cuffs.json"


def test_pressure_surface_separates_warped_and_projected_area():
    nodes = np.array(
        [
            [0, 0, 0],
            [2, 0, 0],
            [2, 2, 0],
            [0, 2, 0],
            [1, 1, 2],
        ],
        dtype=float,
    )
    triangles = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    template = SimpleNamespace(tris=triangles, ids=np.full(4, 176))
    port = geometry._surfaces(template, {"AO": 176}, nodes)["AO"]
    assert port["area_mm2"] == port["summed_triangle_surface_area_mm2"] > 4
    assert port["net_signed_projected_area_mm2"] == pytest.approx(4)
    assert port["summed_absolute_projected_triangle_area_mm2"] == pytest.approx(4)
    assert port["triangles_opposed_to_projection_normal"] == 0
    assert port["max_absolute_distance_to_projection_plane_mm"] == pytest.approx(4 / 3)


def test_phase_signature_names_systolic_large_atrium_and_standard_hearts():
    from cardioforger.components.ct_mesh import raw_ct_geometry as geometry

    base = {"LV": 102.0, "LV_MYO": 102.0, "LA": 67.0, "RA": 70.0, "RV": 108.0}
    standard = geometry.phase_signature(base)
    assert standard["status"] == "standard"
    assert standard["ratios"]["lv_over_lv_myocardium"] == 1.0
    assert geometry.phase_signature({**base, "LV": 43.0, "LV_MYO": 66.0})["status"] == (
        "systolic_like"
    )
    large = geometry.phase_signature({**base, "LA": 92.0, "LV": 78.0, "LV_MYO": 82.0})
    assert large["status"] == "large_atrium" and large["ratios"]["la_over_lv"] > 1.1
    # a systolic scan with a large atrium is named by its LV first
    assert geometry.phase_signature(None)["status"] == "unknown"
    assert geometry.phase_signature({"LV": 1.0})["status"] == "unknown"
    both = geometry.phase_signature({**base, "LV": 54.0, "LV_MYO": 106.0, "LA": 134.0})
    assert both["status"] == "systolic_like"
    assert both["limits"]["la_over_lv_max"] == geometry.PHASE_LA_OVER_LV_MAX
