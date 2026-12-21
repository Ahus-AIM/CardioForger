import hashlib
import json

import numpy as np
import pytest

from cardioforger.valves.shell_annular_refit import (
    load_annular_refit,
    positive_roll_matrix,
    refit_annular_height,
)


def specification():
    return {
        "schema": "aortic-annular-height-refit-v1",
        "ring_angle_rad": [-np.pi, -np.pi / 2, 0, np.pi / 2],
        "ring_height_m": [0.003, 0.003, 0.003, 0.003],
        "nominal_diameter_m": 0.0248,
        "clearance_m": 0.002,
        "radial_power": 2,
        "template_roll_deg": 129.55748132074328,
    }


def test_positive_roll_places_noncoronary_cusp_on_recorded_curtain():
    angle = np.deg2rad(330)
    cusp = np.array([np.cos(angle), np.sin(angle), 0])
    matrix = positive_roll_matrix(specification()["template_roll_deg"])
    placed = cusp @ matrix
    assert np.degrees(np.arctan2(placed[1], placed[0])) == pytest.approx(99.55748132074328)
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-15)
    assert np.linalg.det(matrix) == pytest.approx(1)


def test_height_refit_preserves_radius_axis_and_already_high_points():
    points = np.array([[0.0124, 0, 0], [0, 0, 0.001], [0.0124, 0, 0.010]])
    original = points.copy()
    fitted = refit_annular_height(points, load_annular_refit(specification()))
    np.testing.assert_array_equal(points, original)
    np.testing.assert_array_equal(fitted[:, :2], points[:, :2])
    np.testing.assert_allclose(fitted[:, 2], [0.005, 0.001, 0.010])


def test_refit_checks_prepared_identity_and_rejects_bad_rim(tmp_path):
    source = tmp_path / "aortic.npz"
    source.write_bytes(b"exact prepared input")
    spec = specification()
    spec["source_aortic_npz_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    path = tmp_path / "refit.json"
    path.write_text(json.dumps(spec))
    assert load_annular_refit(path, valve_path=source) == spec
    source.write_bytes(b"another prepared input")
    with pytest.raises(ValueError, match="prepared aortic geometry"):
        load_annular_refit(path, valve_path=source)
    spec["ring_height_m"][0] = float("nan")
    with pytest.raises(ValueError, match="polar rim"):
        load_annular_refit(spec)


def test_refit_requires_its_positive_placement_before_constructing_dynamics():
    from cardioforger.components.shell_heart_valves import ShellHeartValves

    with pytest.raises(ValueError, match="positive template roll"):
        ShellHeartValves("cpu", aortic_attachment_refit=specification())


@pytest.mark.parametrize("candidate", ["shell-img-ch4-root5", "shell-img-ch4-root5-shallow"])
def test_fidelity_profile_accepts_the_refit_candidate_and_file(tmp_path, monkeypatch, candidate):
    from cardioforger.core.main_simulation import FIDELITY_PROFILES, plan_main_simulation
    from tests.test_fidelity import parsed
    from tests.test_main_simulation import main_model

    data = tmp_path / "data"
    main_model(data)
    profile = json.loads(FIDELITY_PROFILES["full"].read_text())
    profile.pop("model", None)  # Explicit earlier refit profile, not the rounded archive default.
    profile["run_options"].update(
        {
            "shell-valve-candidate": candidate,
            "shell-aortic-attachment-refit": "/explicit/refit.json",
            "shell-valve-placement": "/explicit/placement.json",
        }
    )
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    plan = plan_main_simulation(data, tmp_path / "run", profile=path)
    args = parsed(plan["commands"][-1]["argv"], monkeypatch)
    assert args.shell_valve_candidate == candidate
    assert str(args.shell_aortic_attachment_refit) == "/explicit/refit.json"


def test_profile_checkpoint_roundtrip_preserves_identity_and_rejects_changed_profile(monkeypatch):
    import torch

    from cardioforger.components import shell_heart_valves

    def runner(shell, *_):
        x, v = shell.initial_state()
        return lambda: None, x, v, torch.zeros(1, dtype=torch.float64)

    monkeypatch.setattr(shell_heart_valves, "make_runner", runner)
    kwargs = dict(valves=("aortic",), preset="v2r-img-ch4-root5")
    first = shell_heart_valves.ShellHeartValves("cpu", **kwargs)
    saved = first.state_dict(0.0, accepted_pressure_pa_mv_tv_av=torch.zeros(3))
    resumed = shell_heart_valves.ShellHeartValves("cpu", **kwargs)
    resumed.load_state_dict(saved, 0.0)
    assert isinstance(
        resumed.physical_configuration["valves"]["aortic"]["options"]["wall_profile"], list
    )
    assert resumed.physical_configuration == saved["physical_configuration"]
    assert saved["physical_configuration"]["wall_profile_force_law"] == "energy-gradient-v2"
    previous = json.loads(json.dumps(saved["physical_configuration"]))
    previous.pop("wall_profile_force_law")
    with pytest.raises(ValueError, match="physical configuration"):
        resumed.load_state_dict({**saved, "physical_configuration": previous}, 0.0)
    saved["physical_configuration"]["valves"]["aortic"]["options"]["wall_profile"][0][1] += 0.001
    with pytest.raises(ValueError, match="physical configuration"):
        resumed.load_state_dict(saved, 0.0)
