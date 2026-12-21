import json
from pathlib import Path

import numpy as np
import pytest

from cardioforger.components.ct_mesh.heart_pipeline import aorta_source as AS
from cardioforger.components.ct_mesh.heart_pipeline import build as B

CONFIGS = Path(B.__file__).parent / "configs"
ROOT = json.loads((CONFIGS / "case250-v5-cs.json").read_text())["root"]  # case 250's constants
OVERREACH = ROOT["fit_overreach_stations"]


def _arc(n=120, R=40.0):
    """Curved centerline: straight rise then a half circle of radius R (1 mm stations)."""
    up = np.c_[np.zeros(40), np.zeros(40), np.arange(40.0)]
    a = np.linspace(0, np.pi, int(np.pi * R))
    arc = np.c_[R - R * np.cos(a), np.zeros_like(a), 40 + R * np.sin(a)]
    return AS.resample(np.vstack([up, arc[1:]]), 1.0)


def _rings(c, r=12.0, wall=2.0, m=32):
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    e1 = np.cross(t, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(t, e1)
    th = np.linspace(0, 2 * np.pi, m, endpoint=False)
    cs, sn = np.cos(th)[None, :, None], np.sin(th)[None, :, None]

    def ring(rr):
        return c[:, None] + rr * (cs * e1[:, None] + sn * e2[:, None])

    return np.stack([ring(r), ring(r + wall)])


def test_collar_at_collar_height_and_limited_by_wall_end():
    cl = np.c_[np.zeros(200), np.zeros(200), 200 + np.arange(200.0)]
    s, rep = AS.collar_station(cl, 276.0, OVERREACH)
    assert s == 76 and rep["limited_by"] == "collar_height"
    s, rep = AS.collar_station(cl, 276.0, OVERREACH, s_wall_end=52)
    assert s == 44 and rep["limited_by"] == "wall_end"
    s, _ = AS.collar_station(cl, 276.0, OVERREACH, s_wall_end=240)
    assert s == 76


def test_ring_sections_on_a_curved_tube():
    from cardioforger.components.ct_mesh import joint_vessel as V

    ct = _arc()[44:]
    rings = _rings(ct)
    pts, tris = AS.ring_surface(rings[0])
    _, sec = V.fit_sections(ct[5:-5], pts, tris)
    assert np.abs(sec[:, 0] - 12.0).max() < 0.2
    kr = AS.curvature_radius(ct, np.full(len(ct), 14.0))
    assert kr[60:100].mean() == pytest.approx(14.0 / 40.0, rel=0.05)


def test_root_rule_is_exactly_the_case_250_constants_at_its_radius():
    r = AS.root_rule(ROOT["annulus_radius_reference_mm"], 76, ROOT)
    assert r["scale"] == 1.0 and r["sinus_fade"] == (22.0, 35.0)
    assert r["size_knots"] == (0.0, 20.0, 40.0, 76.0)
    r = AS.root_rule(14.4, 44, ROOT)
    assert r["size_knots"][-1] == 44 and r["sinus_fade"][0] < 22
    with pytest.raises(ValueError, match="increasing"):
        AS.root_rule(15.0, 30, ROOT)


def test_the_heart_build_passes_the_config_values_to_the_stage_scripts(tmp_path):
    cfg = json.loads((CONFIGS / "case250-v5-cs.json").read_text())
    cfg["vessel_table"] = "configs/vessel-table-default.json"
    env = B.stage_env(cfg, tmp_path)
    assert json.loads(env["SLIVER_ZONE"]) == cfg["sliver_zone"]
    assert json.loads(env["ROOT_RULE"]) == ROOT
    cfg["sliver_zone"] = "off"
    assert B.stage_env(cfg, tmp_path)["SLIVER_ZONE"] == "off"


def _params(tmp_path, **change):
    cfg = json.loads((CONFIGS / "case250-v3.json").read_text())
    cfg.update(change)
    for key in [k for k, v in change.items() if v is None]:
        cfg.pop(key)
    path = tmp_path / "p.json"
    path.write_text(json.dumps(cfg))
    return path


def test_aorta_source_config_rules(tmp_path):
    cfg = json.loads((CONFIGS / "case250-v3.json").read_text())
    assert "aorta_source" not in cfg
    assert B._ct_env(cfg) == {}
    cfg["aorta_source"] = {"ct_fit": "a", "ct_fit_sha256": "0" * 64}
    p = tmp_path / "p.json"
    p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="collar_s_mm is placed by rule"):
        B.load_params(p, check_hashes=False)
    cfg.pop("collar_s_mm")
    p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match=r"aorta_source\.ct_assessment"):
        B.load_params(p, check_hashes=False)
