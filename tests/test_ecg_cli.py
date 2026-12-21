"""Explicit configuration and truthful offline ECG source/timestamp handling."""

import json
from types import SimpleNamespace

import pytest
from test_ecg_recorder import projector


def test_prepare_requires_an_explicit_config_or_named_uncalibrated_example():
    from cardioforger.cli import main

    arguments = ["ecg-prepare"]
    for flag in ("electrical-prepared", "feedback-prepared", "output"):
        arguments.extend(("--" + flag, "/unused"))
    with pytest.raises(SystemExit) as error:
        main(arguments)
    assert error.value.code == 2


def test_simulation_defaults_leave_ecg_disabled(monkeypatch):
    import cardioforger.cli as cli

    captured = []
    monkeypatch.setattr(cli, "simulate", lambda args: captured.append(args) or 0)
    arguments = ["simulate"]
    for flag in ("case", "electrical", "mapping", "settings", "output"):
        arguments.extend(("--" + flag, "/unused"))
    assert cli.main(arguments) == 0
    assert captured[0].ecg is None
    assert captured[0].ecg_precision == "float64"


def test_fixed_weights_allow_numerical_policy_changes_but_reject_changed_source(tmp_path):
    import torch
    from test_ecg_physics import fixture

    p = projector(tmp_path)
    points, _, _, _ = fixture()
    source = SimpleNamespace(
        points=torch.tensor(points * 1000),
        voltage=torch.zeros(4, dtype=torch.float64),
        metadata={
            "mesh": "fixture",
            "dt_seconds": 4e-5,
            "prepared_dt_seconds": 4e-5,
            "experimental_time_integration": "endpoint",
            "cell_fixtures": {"regenerated": "tables"},
            "sr_release_mode": "conservative",
        },
    )
    p.validate_source(source)
    changed = SimpleNamespace(**vars(source))
    changed.metadata = {**source.metadata, "mesh": "different-source"}
    with pytest.raises(ValueError, match="electrical metadata"):
        p.validate_source(changed)
    reordered = SimpleNamespace(**vars(source))
    reordered.points = source.points.flip(0)
    with pytest.raises(ValueError, match="node ordering/geometry"):
        p.validate_source(reordered)


@pytest.mark.parametrize("explicit_default", [False, True])
def test_ecg_default_acceptance_manifest_text_stays_compatible(explicit_default):
    from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances
    from cardioforger.ecg.cli import _acceptance_description

    heart = SimpleNamespace()
    if explicit_default:
        heart.acceptance_tolerances = AcceptanceTolerances()
    assert _acceptance_description(heart) == (
        "Public coupled step: finite diagnostics; mechanical residual <=1e-7, "
        "minJ >0, pressure-volume error <=1e-7 ml, EP residual <=2e-10; "
        "named ionic/Land admissibility counts zero. Recording never changes acceptance."
    )


def test_configured_ecg_recorder_reports_actual_experimental_acceptance(tmp_path, monkeypatch):
    from test_checkpoint import accepted_state, fake_heart

    import cardioforger.ecg.cli as ecg_cli
    from cardioforger.core.checkpoint import initialize_reporting
    from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances

    heart = fake_heart()
    initialize_reporting(heart, accepted_state())
    heart.electrical.clock_mode = "upstream"
    heart.electrical.time_origin_seconds = 0.0
    heart.acceptance_tolerances = AcceptanceTolerances(
        mechanical_relative=2e-5, cavity_volume_ml=1e-4, electrical_relative=4e-9
    )
    source_checked = []
    projector = SimpleNamespace(validate_source=source_checked.append)
    monkeypatch.setattr(ecg_cli, "ECGProjector", lambda *a, **k: projector)
    captured = {}

    def recorder(actual_projector, **options):
        assert actual_projector is projector
        captured.update(options)
        return SimpleNamespace()

    monkeypatch.setattr(ecg_cli, "ECGRecorder", recorder)
    args = SimpleNamespace(
        ecg=tmp_path / "weights",
        device="cpu",
        ecg_precision="float64",
        ecg_output=None,
        output=tmp_path / "run",
        ecg_sample_ms=1,
    )
    ecg_cli.configure_recorder(heart, args)
    assert source_checked == [heart.electrical]
    actual = heart.acceptance_tolerances.metadata()
    assert captured["source_identity"]["configuration"]["acceptance_tolerances"] == actual
    assert json.dumps(actual, sort_keys=True) in captured["acceptance_policy"]
    assert "pressure-volume error <=1e-7 ml" not in captured["acceptance_policy"]
    assert "postdamping mismatch is reported separately" in captured["acceptance_policy"]
