"""Scenario overlays: resolution, hashing, the unchanged default and the launcher hooks."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from cardioforger.core import scenarios
from cardioforger.core.hashing import file_sha256
from cardioforger.core.main_preparation import CONFIG_NAMES, CONFIGS
from cardioforger.core.main_simulation import THIN_IAS_PROFILE, plan_main_simulation
from cardioforger.core.settings_tree import settings_fingerprint
from cardioforger.core.shape_spec import ShapeSpec
from cardioforger.electrical import activation, conduction
from tests.test_main_simulation import main_model, option

CONDUCTION = CONFIGS / CONFIG_NAMES[0]
SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_main_simulation.py"


def test_shipped_scenarios_resolve_with_distinct_hashes():
    healthy, lbbb, rbbb = (scenarios.resolve_scenario(n) for n in ("healthy", "lbbb", "rbbb"))
    assert healthy.is_default and healthy.resolved == {}
    assert healthy.sha256 == scenarios.canonical_sha256({})
    assert not lbbb.is_default and not rbbb.is_default
    assert len({healthy.sha256, lbbb.sha256, rbbb.sha256}) == 3
    assert lbbb.conduction_sha256 != rbbb.conduction_sha256
    assert lbbb.settings is None and lbbb.profile is None
    assert lbbb.record()["resolved"] == json.loads(scenarios.canonical_json(lbbb.resolved))
    assert lbbb.record()["sources"][0]["name"] == "lbbb"
    assert scenarios.resolve_scenario("lbbb").sha256 == lbbb.sha256  # deterministic
    assert scenarios.resolve_scenario(lbbb) is lbbb


def test_scenarios_stack_in_order_and_names_are_checked(tmp_path):
    both = scenarios.resolve_scenario("lbbb+rbbb")
    assert both.name == "lbbb+rbbb" and both.names == ("lbbb", "rbbb")
    branches = both.conduction["branches"]
    assert set(branches) == {
        "lbb",
        "lbb_anterior",
        "lbb_posterior",
        "lbb_septal",
        "rbb",
        "moderator_band",
    }
    assert set(both.conduction["distal"]) == {"LV", "RV"}
    assert both.sha256 == scenarios.resolve_scenario("rbbb+lbbb").sha256  # same resolved overlay
    assert (
        scenarios.resolve_scenario("healthy+lbbb").sha256
        == scenarios.resolve_scenario("lbbb").sha256
    )
    with pytest.raises(ValueError, match="Unknown scenario"):
        scenarios.resolve_scenario("no-such-scenario")
    with pytest.raises(ValueError, match="lower-case"):
        scenarios.resolve_scenario("LBBB")
    bad = tmp_path / "other.json"
    bad.write_text(json.dumps({**json.loads(scenarios.scenario_path("lbbb").read_text())}))
    with pytest.raises(ValueError, match="must match the file"):
        scenarios.load_scenario(str(bad))


def test_lbbb_overlay_removes_the_left_bundle_and_lv_junction_seeds(tmp_path):
    base = json.loads(CONDUCTION.read_text())
    config = scenarios.apply_conduction_overlay(base, scenarios.resolve_scenario("lbbb").conduction)
    path = tmp_path / "lbbb.json"
    path.write_text(json.dumps(config))
    loaded = conduction.load_config(path)
    names = [b["name"] for b in loaded["branches"]]
    assert names == ["his", "rbb", "moderator_band"]
    assert [d["chamber"] for d in loaded["distal"]] == ["RV"]
    assert loaded["distal"][0]["seeds"] == base["distal"][1]["seeds"]
    # Disabling only the parent is refused by the builder, so the scenario lists the children.
    parent_only = scenarios.apply_conduction_overlay(
        base, {"branches": {"lbb": {"enabled": False}}}
    )
    path.write_text(json.dumps(parent_only))
    with pytest.raises(ValueError, match="earlier enabled parent"):
        conduction.load_config(path)
    rbbb = scenarios.apply_conduction_overlay(base, scenarios.resolve_scenario("rbbb").conduction)
    path.write_text(json.dumps(rbbb))
    assert [d["chamber"] for d in conduction.load_config(path)["distal"]] == ["LV"]
    with pytest.raises(ValueError, match="unknown branches"):
        scenarios.apply_conduction_overlay(base, {"branches": {"left_main": {"enabled": False}}})
    assert base == json.loads(CONDUCTION.read_text())  # never mutated


def test_healthy_is_exactly_the_default_launch(tmp_path):
    main_model(tmp_path)
    plain = plan_main_simulation(tmp_path, tmp_path / "out", profile=THIN_IAS_PROFILE)
    healthy = plan_main_simulation(
        tmp_path, tmp_path / "out", profile=THIN_IAS_PROFILE, scenario="healthy"
    )
    record = healthy.pop("scenario")
    assert healthy == plain
    assert record["name"] == "healthy" and record["resolved"] == {}
    assert record["sha256"] == scenarios.resolve_scenario("healthy").sha256
    assert "electrical" not in record and "settings" not in record


def test_conduction_scenario_selects_the_derived_ep_copy_and_shares_the_ecg(tmp_path):
    main_model(tmp_path)
    lbbb = scenarios.resolve_scenario("lbbb")
    plan = plan_main_simulation(tmp_path, tmp_path / "out", profile=THIN_IAS_PROFILE, scenario=lbbb)
    derived = tmp_path / "scenarios" / lbbb.conduction_sha256[:16]
    assert lbbb.derived_directory(tmp_path) == derived
    for row in plan["commands"]:
        assert option(row["argv"], "electrical") == str(derived / "electrical-main")
        assert option(row["argv"], "mapping") == str(tmp_path / "prepared/mapping")
    assert option(plan["commands"][-1]["argv"], "ecg") == str(tmp_path / "prepared/ecg-main")
    assert plan["electrical"] == str(derived / "electrical-main")
    assert plan["scenario"]["derived_directory"] == str(derived)
    assert (
        plan["profile_sha256"]
        == plan_main_simulation(tmp_path, tmp_path / "out", profile=THIN_IAS_PROFILE)[
            "profile_sha256"
        ]
    )
    with pytest.raises(ValueError, match="no EP/ECG override"):
        plan_main_simulation(
            tmp_path,
            tmp_path / "out",
            profile=THIN_IAS_PROFILE,
            scenario=lbbb,
            electrical=tmp_path / "v",
        )
    with pytest.raises(ValueError, match="prepared main model"):
        plan_main_simulation(
            tmp_path / "none", tmp_path / "out", profile=THIN_IAS_PROFILE, scenario=lbbb
        )


def _write_scenario(path, name, overlays):
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "name": name,
                "description": "test",
                "clinical_intent": "test",
                "overlays": overlays,
                "expected_signature": {"x": 1},
            }
        )
    )
    return path


def test_settings_and_profile_overlays(tmp_path):
    xml = tmp_path / "settings.xml"
    xml.write_text(
        "<settings>M</settings>\n<Circulation><Circs><Circ_1><CircParameters>"
        "<SysPerResist>0.60</SysPerResist><Other>1</Other></CircParameters></Circ_1></Circs>"
        "</Circulation>\n"
    )
    before = xml.read_bytes()
    out = tmp_path / "derived.json"
    sha = scenarios.write_settings(
        xml, {"Circulation.Circs.Circ_1.CircParameters.SysPerResist": 0.9}, out
    )
    assert xml.read_bytes() == before
    derived_doc = json.loads(out.read_text())
    assert derived_doc["tree"]["settings"] == "M"
    parameters = derived_doc["tree"]["Circulation"]["Circs"]["Circ_1"]["CircParameters"]
    assert parameters == {"SysPerResist": 0.9, "Other": 1}
    assert derived_doc["derived_from"]["source_xml_sha256"] == hashlib.sha256(before).hexdigest()
    assert sha == settings_fingerprint(out) != derived_doc["derived_from"]["source_xml_sha256"]
    # The slash spelling of the path is the same element.
    slash = tmp_path / "slash.json"
    assert (
        scenarios.write_settings(
            xml, {"Circulation/Circs/Circ_1/CircParameters/SysPerResist": 0.9}, slash
        )
        == sha
    )
    with pytest.raises(ValueError, match="matches 0 elements"):
        scenarios.write_settings(xml, {"Circulation.Missing": 1}, out)
    with pytest.raises(ValueError, match="not a value element"):
        scenarios.write_settings(xml, {"Circulation.Circs": 1}, out)

    afterload = _write_scenario(
        tmp_path / "high-afterload.json",
        "high-afterload",
        {
            "settings": {"Circulation.Circs.Circ_1.CircParameters.SysPerResist": 0.9},
            "profile": {"run_options": {"linear-iterations": 300}, "run_flags": ["inexact-newton"]},
        },
    )
    main_model(tmp_path)
    scenario = scenarios.resolve_scenario(f"lbbb+{afterload}")
    assert scenario.names == ("lbbb", "high-afterload")
    assert (
        scenario.expected_signature["x"] == 1 and scenario.expected_signature["qrs_ms_min"] == 120
    )
    plan = plan_main_simulation(
        tmp_path, tmp_path / "out", profile=THIN_IAS_PROFILE, scenario=scenario
    )
    seed, coupled = plan["commands"]
    derived = tmp_path / "out.settings.json"
    assert option(seed["argv"], "settings") == str(derived)
    assert option(coupled["argv"], "settings") == str(derived)
    assert option(coupled["argv"], "linear-iterations") == "300"
    assert "--inexact-newton" in coupled["argv"]
    assert plan["scenario"]["settings"]["overrides"] == scenario.settings
    assert plan["scenario"]["settings"]["source"] == str(
        (tmp_path / "source/JPhys/settings/ultrasound_IV.xml").resolve()
    )
    assert not derived.exists()  # written by the launch, not by planning
    with pytest.raises(ValueError, match="Invalid main profile option"):
        plan_main_simulation(
            tmp_path,
            tmp_path / "out",
            profile=THIN_IAS_PROFILE,
            scenario=_write_scenario(
                tmp_path / "bad.json", "bad", {"profile": {"run_options": {"steps": 3}}}
            ),
        )


def test_cli_parses_stacked_scenarios_and_defaults_the_output(tmp_path):
    main_model(tmp_path / "data")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    base = [
        sys.executable,
        str(SCRIPT),
        "--heart",
        "karlsruhe",
        "--dry-run",
        "--profile",
        str(THIN_IAS_PROFILE),
        "--data-dir",
        "data",
    ]
    plan = json.loads(
        subprocess.run(
            [*base, "--scenario", "lbbb+rbbb"],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    assert plan["scenario"]["name"] == "lbbb+rbbb"
    assert plan["scenario"]["sha256"] == scenarios.resolve_scenario("lbbb+rbbb").sha256
    assert plan["commands"][-1]["output"] == str(tmp_path / "runs/data/lbbb+rbbb")
    assert option(plan["commands"][-1]["argv"], "electrical").startswith(
        str(tmp_path / "data/scenarios/")
    )
    default = json.loads(
        subprocess.run(
            base, cwd=tmp_path, env=env, check=True, capture_output=True, text=True
        ).stdout
    )
    assert default["scenario"]["name"] == "healthy"
    assert default["commands"][-1]["output"] == str(tmp_path / "runs/data/healthy")
    result = subprocess.run(
        [*base, "--scenario", "nope"], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert result.returncode == 2 and "Unknown scenario" in result.stderr


def test_lbbb_preparation_on_the_main_data_leaves_the_lv_without_junctions():
    """External fixture: a prepared main model (CARDIAC_MAIN_DATA); reuses the cached copy."""
    data = os.environ.get("CARDIAC_MAIN_DATA")
    if not data or not (Path(data) / "main-prepared.json").is_file():
        pytest.skip("Requires CARDIAC_MAIN_DATA pointing at a prepared main model")
    record = scenarios.prepare_scenario_electrical(data, "lbbb")
    assert record["junctions_by_chamber"]["LV"] == 0
    # The main preparation's network step (main_preparation.prepare_thin_ias_data).
    base = json.loads(
        (Path(data) / "prepared/electrical-conduction/conduction-report.json").read_text()
    )["junctions_by_chamber"]
    assert record["branches"] == ["his", "moderator_band", "rbb"]
    derived = scenarios.resolve_scenario("lbbb").derived_directory(data)
    manifest = json.loads((derived / "electrical-main/manifest.json").read_text())
    assert manifest["activation_sequence"]["conduction_system"]["junctions"] == base["RV"]
    assert scenarios.read_scenario_manifest(derived, data, scenarios.resolve_scenario("lbbb"))
    with pytest.raises(ValueError, match="another conduction/stimulation overlay"):
        scenarios.read_scenario_manifest(derived, data, scenarios.resolve_scenario("rbbb"))


@pytest.mark.parametrize(
    "path", sorted(scenarios.SCENARIO_ROOT.glob("*.json")), ids=lambda p: p.stem
)
def test_catalog_is_resolvable_and_conduction_is_valid(path, tmp_path):
    scenario = scenarios.resolve_scenario(str(path))
    assert scenario.sha256 == scenarios.resolve_scenario(str(path)).sha256
    assert all(len(s["sha256"]) == 64 for s in scenario.sources)
    if scenario.conduction:
        target = tmp_path / "config.json"
        target.write_text(
            json.dumps(
                scenarios.apply_conduction_overlay(
                    json.loads(CONDUCTION.read_text()), scenario.conduction
                )
            )
        )
        config = conduction.load_config(target)
        active = {b["name"] for b in config["branches"]}
        assert all(seed["branch"] in active for d in config["distal"] for seed in d["seeds"])


def test_references_conflicts_and_explicit_replacement(tmp_path):
    key = "Materials.Mat_31.Land17.Tref"
    first = _write_scenario(
        tmp_path / "first.json", "first", {"settings": {key: {"multiply": 0.7, "unit": "kPa"}}}
    )
    second = _write_scenario(
        tmp_path / "second.json", "second", {"settings": {key: {"multiply": 0.6, "unit": "kPa"}}}
    )
    with pytest.raises(ValueError, match="Conflicting composition"):
        scenarios.resolve_scenario(f"{first}+{second}")
    doc = json.loads(second.read_text())
    doc["override_policy"] = "replace"
    second.write_text(json.dumps(doc))
    assert scenarios.resolve_scenario(f"{first}+{second}").settings[key]["multiply"] == 0.6
    assert (
        scenarios.resolve_scenario(f"{first}+{first}").sha256
        == scenarios.resolve_scenario(first).sha256
    )
    combined = scenarios.resolve_scenario("reduced-biventricular-tension")
    assert (
        combined.sha256
        == scenarios.resolve_scenario("reduced-rv-tension+reduced-lv-tension").sha256
    )
    assert {s["name"] for s in combined.sources} >= {
        "lv-active-tension-down",
        "rv-active-tension-down",
    }
    # References are relative to the top document, and nested cycles are diagnosed.
    for name, ref in (("a", "b"), ("b", "a")):
        file = _write_scenario(tmp_path / f"{name}.json", name, {})
        doc = json.loads(file.read_text())
        doc["references"] = [ref]
        file.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Cyclic"):
        scenarios.resolve_scenario(tmp_path / "a.json")
    (tmp_path / "b.json").unlink()
    with pytest.raises(ValueError, match="Unknown scenario"):
        scenarios.resolve_scenario(tmp_path / "a.json")


@pytest.mark.parametrize(
    "change",
    [
        {"unknown": 1},
        {"references": ["../escape"]},
        {"override_policy": "implicit"},
        {"overlays": {"conduction": {"typo": 1}}},
        {"overlays": {"conduction": {"branches": {"lbb": {"enabld": False}}}}},
        {"overlays": {"conduction": {"distal": {"LV": {"exclude_seed_branches": ["rbb"]}}}}},
        {"overlays": {"conduction": {"class_velocity_m_s": {"distal": 0.2}}}},
        {
            "overlays": {
                "settings": {"Materials.Mat_31.Land17.Tref": {"multiply": 0.7, "unit": "Pa"}}
            }
        },
        {
            "overlays": {
                "settings": {"Materials.Mat_31.Land17.Tref": {"multiply": -1, "unit": "kPa"}}
            }
        },
        {
            "overlays": {
                "settings": {"Materials.Mat_31.Land17.Tref": {"multiply": True, "unit": "kPa"}}
            }
        },
        {
            "overlays": {
                "settings": {
                    "Materials.Mat_31.Land17.Tref": {"multiply": float("nan"), "unit": "kPa"}
                }
            }
        },
        {
            "overlays": {
                "settings": {"Materials.Mat_99.Land17.Tref": {"multiply": 0.7, "unit": "kPa"}}
            }
        },
    ],
)
def test_invalid_composable_documents_are_rejected(tmp_path, change):
    path = _write_scenario(tmp_path / "bad.json", "bad", {})
    doc = json.loads(path.read_text())
    path.write_text(json.dumps({**doc, **change}))
    with pytest.raises(ValueError):
        scenarios.resolve_scenario(path)


def test_duplicate_keys_are_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"schema":1,"schema":1}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        scenarios.resolve_scenario(path)


def test_fascicular_composition_removes_only_corresponding_distal_seeds(tmp_path):
    base = json.loads(CONDUCTION.read_text())
    both = scenarios.resolve_scenario("lafb+lpfb")
    assert both.sha256 == scenarios.resolve_scenario("lpfb+lafb").sha256
    config = scenarios.apply_conduction_overlay(base, both.conduction)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    loaded = conduction.load_config(path)
    assert [s["branch"] for s in loaded["distal"][0]["seeds"]] == ["lbb_septal"]
    assert loaded["distal"][1] == base["distal"][1]


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_loaded_loading_and_regional_tension_directional_signatures(tmp_path, device):
    import torch

    from cardioforger.coupling.circulation import WholeHeartCirculation
    from cardioforger.mechanics.activation import Land17

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable; CPU reference checked separately")
    source = tmp_path / "settings.xml"
    source.write_text(
        json.loads((Path(__file__).parent / "test_cardiac_models_golden.json").read_text())[
            "settings_xml"
        ]
    )
    baseline = WholeHeartCirculation(source, device=device)
    volumes = torch.tensor([140, 80, 140, 80], device=device, dtype=torch.float64)
    pressures = torch.tensor([8, 4, 4, 8], device=device, dtype=torch.float64)
    state = baseline.initial_state(volumes)
    expected = baseline.algebraics(state, pressures)
    for name, index, factor in (
        ("high-systemic-resistance", 8, 1 / 1.5),
        ("low-systemic-resistance", 8, 1 / 0.7),
        ("high-pulmonary-resistance", 10, 1 / 1.5),
        ("low-systemic-compliance", 1, 1 / 0.7),
        ("low-pulmonary-compliance", 5, 1 / 0.7),
    ):
        target = tmp_path / f"{name}.json"
        scenarios.write_settings(source, scenarios.resolve_scenario(name).settings, target)
        model = WholeHeartCirculation(target, device=device)
        actual = model.algebraics(state, pressures)
        torch.testing.assert_close(actual[index], expected[index] * factor)
        # Exercise the loaded CUDA RK4 parameters against the retained CPU reference.
        advanced = model.advance(state, 0.001, pressures)
        cpu_model = WholeHeartCirculation(target, device="cpu")
        cpu_advanced = cpu_model.advance(state.cpu(), 0.001, pressures.cpu())
        torch.testing.assert_close(advanced.cpu(), cpu_advanced, rtol=3e-12, atol=2e-10)
        torch.testing.assert_close(advanced[:8].sum(), state[:8].sum())
        # Native ODE conserves total volume, including altered peripheral flows.
        torch.testing.assert_close(
            model.rates(state, pressures)[:8].sum(),
            torch.zeros((), device=device, dtype=torch.float64),
            atol=1e-10,
            rtol=0,
        )
        assert settings_fingerprint(target) != settings_fingerprint(source)
    for name, factor in (("low-blood-volume", 0.9), ("high-blood-volume", 1.1)):
        target = tmp_path / f"{name}.json"
        scenarios.write_settings(source, scenarios.resolve_scenario(name).settings, target)
        model = WholeHeartCirculation(target, device=device)
        actual = model.initial_state(volumes)
        assert actual[:8].sum().item() == pytest.approx(baseline.total_volume_ml * factor)
        torch.testing.assert_close(
            actual[2] - state[2],
            torch.as_tensor(
                baseline.total_volume_ml * (factor - 1), device=device, dtype=torch.float64
            ),
        )
        torch.testing.assert_close(model.cavity_volumes(actual), volumes)
    target = tmp_path / "pooling.json"
    scenarios.write_settings(source, scenarios.resolve_scenario("venous-pooling").settings, target)
    pooled = WholeHeartCirculation(target, device=device)
    torch.testing.assert_close(pooled.initial_state(volumes), state)
    drop = 0.1 * baseline.parameters["SysVenVolumeUnstr"] / baseline.parameters["SysVenCompli"]
    assert pooled.algebraics(state, pressures)[2].item() == pytest.approx(expected[2].item() - drop)
    base_land = Land17([30, 31, 32, 33, 34], source, device=device)
    for name, factors in (
        ("reduced-lv-tension", [1, 0.7, 1, 1, 1]),
        ("reduced-rv-tension", [0.7, 1, 1, 1, 1]),
        ("reduced-biventricular-tension", [0.7, 0.7, 1, 1, 1]),
    ):
        target = tmp_path / f"{name}.json"
        scenarios.write_settings(source, scenarios.resolve_scenario(name).settings, target)
        model = Land17([30, 31, 32, 33, 34], target, device=device)
        ratio = torch.tensor(factors, device=device, dtype=torch.float64)
        torch.testing.assert_close(model.parameters["Tref"], base_land.parameters["Tref"] * ratio)
        # A common occupied-crossbridge history and unit stretch isolate active tension.
        accepted = base_land.initial_state()
        accepted.values[:, 0] = 0.1
        stretch = torch.ones(5, device=device, dtype=torch.float64)
        calcium = stretch * 0.0005
        _, reference = base_land.evaluate(accepted, 0.0005, stretch, calcium)
        _, actual = model.evaluate(accepted, 0.0005, stretch, calcium)
        torch.testing.assert_close(actual, reference * ratio)
        assert actual[4] == 0


def test_distal_velocity_reaches_the_final_prepared_network(tmp_path, monkeypatch):
    """Manufactured graph through the real property writer; geometry is shared exactly."""
    import shutil

    import numpy as np

    from cardioforger.core import main_preparation
    from cardioforger.electrical import av_node_prepare
    from cardioforger.electrical.purkinje import NETWORK_FILE

    data = tmp_path / "data"
    data.mkdir()
    (data / "main-prepared.json").write_text("{}")
    monkeypatch.setattr(
        main_preparation, "read_main_manifest", lambda _: {"model": "manufactured", "ecg": "ecg"}
    )

    def prepare_graph(electrical, case, config_path, output):
        output.mkdir()
        config = conduction.load_config(config_path)
        sha, _ = conduction.write_network(
            output,
            points_mm=[[0, 0, 0], [1, 0, 0], [2, 0, 0]],
            edges=[[0, 1], [1, 2]],
            edge_class=np.array([0, 3]),
            node_class=np.array([0, 0, 3]),
            classes=config["classes"],
            calibration=config["calibration"],
            membrane_capacitance=0.01,
            links=(np.array([], dtype=int), np.array([], dtype=int), np.array([])),
            stimulus_nodes=[0],
            junction_nodes=[],
        )
        (output / "manifest.json").write_text(
            json.dumps(
                {
                    "activation_sequence": {
                        "name": "manufactured",
                        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                        "conduction_system": {
                            "cell_model": config["cell_model"],
                            "network_sha256": sha,
                        },
                    }
                }
            )
        )
        return {
            "junctions_by_chamber": {},
            "branches": [b["name"] for b in config["branches"]],
            "network_sha256": sha,
        }

    monkeypatch.setattr(conduction, "prepare_conduction", prepare_graph)
    monkeypatch.setattr(
        av_node_prepare,
        "prepare_av_node",
        lambda source, case, config, output: shutil.copytree(source, output),
    )
    scenario = scenarios.resolve_scenario("slow-distal-purkinje")
    scenarios.prepare_scenario_electrical(data, scenario)
    target = scenario.derived_directory(data)
    base = np.load(target / "electrical-av" / NETWORK_FILE)
    actual = np.load(target / "electrical-main" / NETWORK_FILE)
    for key in base.files:
        if key != "edge_conductance_s":
            np.testing.assert_array_equal(actual[key], base[key])
    # His uses the unchanged shipped 1.08 m/s property; distal uses 2, rather than 3.
    props = json.loads((target / "electrical-main/conduction-parameters.json").read_text())
    assert props["class_velocity_m_s"]["distal"] == 2.0
    assert props["class_velocity_m_s"]["his"] == 1.08
    assert actual["edge_conductance_s"][1] < base["edge_conductance_s"][1]
    cfg = json.loads(CONDUCTION.read_text())
    ratio = conduction.class_conductivity(
        {**cfg["classes"]["distal"], "conduction_velocity_m_s": 2}, cfg["calibration"]
    ) / conduction.class_conductivity(cfg["classes"]["distal"], cfg["calibration"])
    assert actual["edge_conductance_s"][1] == pytest.approx(base["edge_conductance_s"][1] * ratio)
    # A second request reuses only the matching, complete manifest.
    assert (
        scenarios.prepare_scenario_electrical(data, scenario)["conduction_overlay_sha256"]
        == scenario.conduction_sha256
    )


def test_path_aliases_cannot_bypass_composition_conflicts(tmp_path):
    first = _write_scenario(
        tmp_path / "first.json", "first", {"settings": {"Materials.Mat_31.Land17.Tref": 280}}
    )
    second = _write_scenario(
        tmp_path / "second.json", "second", {"settings": {"Materials/Mat_31/Land17/Tref": 240}}
    )
    with pytest.raises(ValueError, match="Conflicting"):
        scenarios.resolve_scenario(f"{first}+{second}")


@pytest.mark.parametrize(
    "name", ["high-systemic-resistance", "low-blood-volume", "reduced-lv-tension"]
)
def test_physical_scenarios_cannot_resume_an_incompatible_settings_checkpoint(tmp_path, name):
    import torch

    from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint
    from tests.test_checkpoint import accepted_state, fake_heart

    source = tmp_path / "settings.xml"
    source.write_text(
        json.loads((Path(__file__).parent / "test_cardiac_models_golden.json").read_text())[
            "settings_xml"
        ]
    )
    target = tmp_path / "settings.json"
    scenarios.write_settings(source, scenarios.resolve_scenario(name).settings, target)
    original = fake_heart()
    original.runtime_settings_sha256 = settings_fingerprint(source)
    saved = tmp_path / "checkpoint.pt"
    save_checkpoint(saved, original, accepted_state())
    changed = fake_heart(fill=-999)
    changed.runtime_settings_sha256 = settings_fingerprint(target)
    voltage = changed.electrical.voltage.clone()
    with pytest.raises(ValueError, match="runtime settings"):
        load_checkpoint(saved, changed)
    assert torch.equal(changed.electrical.voltage, voltage)
    assert changed.electrical.steps == 0


def test_legacy_block_overlay_identities_are_unchanged():
    for name in ("healthy", "lbbb", "rbbb"):
        original = json.loads(scenarios.scenario_path(name).read_text())["overlays"]
        assert scenarios.resolve_scenario(name).sha256 == scenarios.canonical_sha256(original)


def test_shape_scenarios_stack_conflict_and_take_continuous_values(tmp_path):
    enlarged = {"la_volume_factor": 1.6, "la_conductivity_factor": 0.5625}
    assert scenarios.resolve_scenario("la-enlarged").shape == enlarged
    stacked = scenarios.resolve_scenario("la-enlarged+lbbb")
    assert stacked.shape == enlarged and stacked.conduction
    assert stacked.sha256 == scenarios.resolve_scenario("lbbb+la-enlarged").sha256
    with pytest.raises(ValueError, match="Conflicting"):
        scenarios.resolve_scenario("lv-wall-thick+lv-wall-thin")
    base = scenarios.resolve_scenario("la-enlarged")
    continuous = scenarios.with_shape(base, ["la_volume_factor=1.37", "lv_wall_factor=1.2"])
    assert continuous.shape == {**enlarged, "la_volume_factor": 1.37, "lv_wall_factor": 1.2}
    assert continuous.sha256 != base.sha256 and continuous.name.startswith("la-enlarged+shape-")
    assert scenarios.with_shape(base, []) is base
    data = tmp_path / "main-root12"
    assert scenarios.shape_directory(data, base).parent == tmp_path / "main-root12.shapes"
    assert scenarios.shape_directory(data, base) != scenarios.shape_directory(data, continuous)
    for bad in (["la_volume_factor"], ["la_volume_factor=x"], ["unknown=1"], ["lv_wall_factor=-1"]):
        with pytest.raises(ValueError):
            scenarios.with_shape(base, bad)
    assert not scenarios.resolve_scenario("healthy").shape


def test_shape_parameters_refuse_a_scalar_shift_and_a_fractional_seed():
    """A one-number apex shift was a bare TypeError and a fractional seed was cut to an integer
    (or, in a scenario file, crashed the seeded field hours into the preparation)."""
    base = scenarios.resolve_scenario("healthy")
    for bad in (["apex_shift_mm=2"], ["random_seed=1.5"]):
        with pytest.raises(ValueError, match=r"apex_shift_mm|random_seed"):
            scenarios.with_shape(base, bad)
    assert scenarios.with_shape(base, ["random_seed=3"]).shape == {"random_seed": 3}
    assert scenarios.with_shape(base, ["apex_shift_mm=2,1"]).shape == {"apex_shift_mm": [2.0, 1.0]}
    for bad in ({"apex_shift_mm": 2.0}, {"random_seed": 1.5}, {"random_seed": True}):
        with pytest.raises(ValueError, match=r"apex_shift_mm|random_seed"):
            ShapeSpec.from_dict(bad)


def test_unfinished_shape_folder_is_not_reused(tmp_path, monkeypatch):
    scenario = scenarios.resolve_scenario("la-enlarged")
    data = tmp_path / "main-root12"
    target = scenarios.shape_directory(data, scenario)
    target.mkdir(parents=True)
    (target / "main-prepared.json").write_text("{}")
    calls = []
    monkeypatch.setattr(scenarios.subprocess, "run", lambda *a, **k: calls.append(a))
    scenarios.prepare_scenario_shape(data, scenario)
    assert len(calls) == 1
    (target / "shape-variant.json").write_text("{}")
    assert scenarios.prepare_scenario_shape(data, scenario) == target
    assert len(calls) == 1


class _FakeCoordinates:
    """Three ventricular nodes 10, 11, 12 at 0, 5 and 20 mm; the site selects by radius."""

    nodes = __import__("numpy").array([10, 11, 12])

    def select(self, site, endocardial_mm, septal_mm):
        import numpy as np

        near = np.array([0.0, 5.0, 20.0]) <= site["radius_mm"]
        return np.flatnonzero(near), 0

    def describe(self, local):
        return {"nodes": len(local)}


def test_stimulation_overlay_table_reschedules_sinus_and_adds_foci():
    import numpy as np

    from cardioforger.electrical import activation

    atrial = np.array([[1, 80.0, 0.8, 0.003, 0.0], [2, 80.0, 0.8, 0.003, 0.0]])
    focus = {
        "name": "f",
        "chamber": "LV",
        "wall": "free",
        "height": 0.4,
        "angle_deg": 180,
        "radius_mm": 6.0,
        "period_s": 0.3333,
        "offset_s": 0.3,
    }
    table, report = activation.stimulation_overlay_table(
        atrial, _FakeCoordinates(), {"sinus": {"period_s": 0.5}, "ventricular_foci": [focus]}
    )
    assert table.shape == (4, 5)
    assert np.allclose(table[:2, 2], 0.5) and np.allclose(table[:2, 1], 80.0)
    assert table[2:, 0].tolist() == [10, 11]
    assert np.allclose(table[2:, 1:], [[-40.0, 0.3333, 0.003, 0.3]] * 2)
    assert report["sinus"] == {"rows": 2, "period_s": 0.5}
    assert report["ventricular_foci"][0]["nodes"] == 2
    silent, report = activation.stimulation_overlay_table(
        atrial, _FakeCoordinates(), {"sinus": {"enabled": False}, "ventricular_foci": [focus]}
    )
    assert silent[:, 0].tolist() == [10, 11] and report["sinus"]["enabled"] is False
    with pytest.raises(ValueError, match="after the conduction preparation"):
        activation.stimulation_overlay_table(
            np.array([[10, -80.0, 0.8, 0.003, 0.16]]),
            _FakeCoordinates(),
            {"sinus": {"period_s": 0.5}},
        )
    second = {**focus, "name": "g", "radius_mm": 6.0}
    with pytest.raises(ValueError, match="selects no free nodes"):
        activation.stimulation_overlay_table(
            atrial, _FakeCoordinates(), {"ventricular_foci": [focus, second]}
        )


@pytest.mark.parametrize(
    "overlay",
    [
        {},
        {"sinus": {"period_s": -1}},
        {"sinus": {"rate": 1}},
        {"ventricular_foci": {"name": "x"}},
        {
            "ventricular_foci": [
                {
                    "name": "x",
                    "chamber": "LV",
                    "wall": "free",
                    "height": 0.4,
                    "angle_deg": 0,
                    "radius_mm": 6,
                    "period_s": 0.3,
                }
            ]
        },
        {
            "ventricular_foci": [
                {
                    "name": "x",
                    "chamber": "LA",
                    "wall": "free",
                    "height": 0.4,
                    "angle_deg": 0,
                    "radius_mm": 6,
                    "period_s": 0.3,
                    "offset_s": 0,
                }
            ]
        },
        {
            "ventricular_foci": [
                {
                    "name": "x",
                    "chamber": "LV",
                    "wall": "free",
                    "height": 0.4,
                    "angle_deg": 0,
                    "radius_mm": 6,
                    "period_s": 0.3,
                    "offset_s": 0,
                    "amplitude": 80,
                }
            ]
        },
        {
            "ventricular_foci": [
                {
                    "name": "x",
                    "chamber": "LV",
                    "wall": "free",
                    "height": 0.4,
                    "angle_deg": 0,
                    "radius_mm": 6,
                    "period_s": 0.3,
                    "offset_s": 0,
                },
                {
                    "name": "x",
                    "chamber": "RV",
                    "wall": "free",
                    "height": 0.4,
                    "angle_deg": 0,
                    "radius_mm": 6,
                    "period_s": 0.3,
                    "offset_s": 0,
                },
            ]
        },
    ],
)
def test_invalid_stimulation_overlays_are_rejected(tmp_path, overlay):
    from cardioforger.electrical.activation import validate_stimulation_overlay

    with pytest.raises(ValueError):
        validate_stimulation_overlay(overlay)
    path = _write_scenario(tmp_path / "bad.json", "bad", {"stimulation": overlay})
    with pytest.raises(ValueError):
        scenarios.load_scenario(str(path))


FOCUS = {
    "name": "f",
    "chamber": "LV",
    "wall": "free",
    "height": 0.4,
    "angle_deg": 180,
    "radius_mm": 6.0,
    "period_s": 0.4,
    "offset_s": 0.3,
}


@pytest.mark.parametrize(
    "change",
    [
        {"angle_deg": float("nan")},
        {"radius_mm": float("nan")},
        {"period_s": float("nan")},
        {"offset_s": float("inf")},
        {"period_s": True},
        {"height": "0.4"},
        {"amplitude": float("nan")},
    ],
)
def test_focus_numbers_must_be_finite_real_numbers(change):
    """A NaN passes every ``<=`` check: a NaN angle placed the focus at the first candidate node
    and a NaN period crashed in the stimulus clock."""
    from cardioforger.electrical.activation import validate_stimulation_overlay

    with pytest.raises(ValueError, match="finite numbers"):
        validate_stimulation_overlay({"ventricular_foci": [{**FOCUS, **change}]})
    validate_stimulation_overlay({"ventricular_foci": [FOCUS]})
    with pytest.raises(ValueError, match="sinus period_s"):
        validate_stimulation_overlay({"sinus": {"period_s": True}})


def test_stimulation_scenarios_select_a_derived_ep_copy_and_keep_conduction_identities(tmp_path):
    main_model(tmp_path)
    vt = scenarios.resolve_scenario("vt-lv-free-wall")
    assert vt.conduction is None and vt.stimulation is not None
    assert vt.electrical == {"stimulation": vt.stimulation}
    schedules = activation.focus_schedules(vt.stimulation)
    assert vt.electrical_sha256 == scenarios.canonical_sha256(
        {**vt.electrical, "focus_schedules": schedules}
    )
    assert vt.electrical_sha256 != vt.conduction_sha256
    vt_sha256 = vt.electrical_sha256
    # The identity covers the effective schedules, so a changed stimulus default prepares a
    # new copy under another folder instead of overwriting the one saved runs bind to.
    with mock.patch.object(activation, "ECTOPIC_AMPLITUDE", -80.0):
        assert activation.focus_schedules(vt.stimulation)[0]["amplitude"] == -80.0
        assert vt.electrical_sha256 != scenarios.canonical_sha256(
            {**vt.electrical, "focus_schedules": schedules}
        )
        assert vt.derived_directory(tmp_path) != tmp_path / "scenarios" / vt_sha256[:16]
    derived = tmp_path / "scenarios" / vt.electrical_sha256[:16]
    assert vt.derived_directory(tmp_path) == derived
    plan = plan_main_simulation(tmp_path, tmp_path / "out", profile=THIN_IAS_PROFILE, scenario=vt)
    assert plan["electrical"] == str(derived / "electrical-main")
    assert option(plan["commands"][-1]["argv"], "ecg") == str(tmp_path / "prepared/ecg-main")
    # Conduction-only scenarios keep their folders: the derived identity is the conduction hash.
    lbbb = scenarios.resolve_scenario("lbbb")
    assert lbbb.electrical_sha256 == lbbb.conduction_sha256
    assert lbbb.derived_directory(tmp_path) == tmp_path / "scenarios" / lbbb.conduction_sha256[:16]
    both = scenarios.resolve_scenario("lbbb+vt-lv-free-wall")
    assert both.conduction == lbbb.conduction and both.stimulation == vt.stimulation
    assert both.electrical_sha256 not in (lbbb.electrical_sha256, vt.electrical_sha256)
    # Stacking concatenates foci and merges the sinus schedule; conflicting periods are rejected.
    mixed = scenarios.resolve_scenario("sinus-tachycardia+pvc-bigeminy-rvot")
    assert mixed.stimulation["sinus"] == {"period_s": 0.5}
    assert [f["name"] for f in mixed.stimulation["ventricular_foci"]] == ["rvot_focus"]
    poly = scenarios.resolve_scenario("polymorphic-vt-surrogate+pvc-bigeminy-rvot")
    assert len(poly.stimulation["ventricular_foci"]) == 4
    with pytest.raises(ValueError, match="Conflicting composition"):
        scenarios.resolve_scenario("sinus-tachycardia+sinus-bradycardia")
    assert scenarios.resolve_scenario("healthy").is_default


def test_derived_copy_prepared_under_another_focus_schedule_is_not_reused(tmp_path, monkeypatch):
    from cardioforger.electrical import activation

    main_model(tmp_path)
    vt = scenarios.resolve_scenario("vt-lv-free-wall")
    derived = vt.derived_directory(tmp_path)
    (derived / "electrical-main").mkdir(parents=True)
    (derived / "electrical-main" / "manifest.json").write_text("{}")
    report = {"ventricular_foci": activation.focus_schedules(vt.stimulation)}
    record = {
        "schema": 1,
        "status": "complete",
        "model": scenarios.MODEL,
        "electrical": "electrical-main",
        "main_manifest_sha256": file_sha256(tmp_path / "main-prepared.json"),
        "conduction_overlay_sha256": vt.conduction_sha256,
        "electrical_overlay_sha256": vt.electrical_sha256,
        "stimulation_report": report,
    }
    (derived / scenarios.MANIFEST).write_text(json.dumps(record))
    assert scenarios.read_scenario_manifest(derived, tmp_path, vt)["stimulation_report"] == report
    # The same overlay prepared when the default amplitude was the upstream -80 is refused.
    stale = json.loads(json.dumps(record))
    stale["stimulation_report"]["ventricular_foci"][0]["amplitude"] = -80.0
    (derived / scenarios.MANIFEST).write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="another focus schedule"):
        scenarios.read_scenario_manifest(derived, tmp_path, vt)
    assert (
        activation.focus_schedules(vt.stimulation)[0]["amplitude"] == activation.ECTOPIC_AMPLITUDE
    )
