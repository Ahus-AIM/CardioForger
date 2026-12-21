"""Aortic wall stiffening of a prepared case and its launch option."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.components.ct_mesh import aortic_wall, first_beat


def _case_directory(tmp_path):
    root = tmp_path / "source" / "250"
    for part in ("case", "ep/prepared/mapping", "ep/prepared/electrical-main", "export/settings"):
        (root / part).mkdir(parents=True)
    parameters = np.arange(5 * 11, dtype=np.float64).reshape(5, 11) + 1.0
    np.savez(root / "case/case.npz", parameters=parameters, cells=np.arange(20).reshape(5, 4))
    (root / "case/case.json").write_text(json.dumps({"units": "metres"}))
    (root / "ep/prepared/mapping/mapping.npz").write_bytes(b"mapping")
    (root / "ep/prepared/mapping/mapping.json").write_text("{}")
    (root / "export/settings/ultrasound_IV.xml").write_text("<x/>")
    (root / "pipeline.json").write_text("{}")
    return root, parameters


def test_only_the_moduli_of_the_selected_cells_change():
    parameters = np.arange(5 * 11, dtype=np.float64).reshape(5, 11) + 1.0
    mask = np.array([True, False, True, False, False])
    out = aortic_wall.stiffen_parameters(parameters, mask, 2.5)
    assert np.array_equal(out[~mask], parameters[~mask])
    assert np.array_equal(out[mask][:, [0, *range(3, 11)]], parameters[mask][:, [0, *range(3, 11)]])
    assert np.allclose(out[mask][:, 1:3], 2.5 * parameters[mask][:, 1:3])
    assert not np.shares_memory(out, parameters)


def test_the_stiffened_case_has_the_layout_of_the_source_and_records_its_selection(tmp_path):
    root, parameters = _case_directory(tmp_path)
    mask = np.array([True, True, False, False, False])
    record = {"factor": 3.0, "selected_cells": 2}
    out = aortic_wall.write_stiffened_case(root, tmp_path / "stiff" / "250", mask, 3.0, record)
    with np.load(out / "case/case.npz") as data:
        assert np.allclose(data["parameters"][:2, 1:3], 3.0 * parameters[:2, 1:3])
        assert np.array_equal(data["parameters"][2:], parameters[2:])
        assert np.array_equal(data["cells"], np.arange(20).reshape(5, 4))
    assert aortic_wall.case_record(out / "case/case.json") == record
    assert json.loads((out / "case/case.json").read_text())["units"] == "metres"
    # the launch directory holds the stiffened case; everything else is the source's
    assert (out / "launch-prepared/mechanics/case.npz").read_bytes() == (
        out / "case/case.npz"
    ).read_bytes()
    assert (out / "pipeline.json").is_symlink() and (out / "ep").is_symlink()
    # the source case is untouched
    assert aortic_wall.case_record(root / "case/case.json") is None
    with np.load(root / "case/case.npz") as data:
        assert np.array_equal(data["parameters"], parameters)
    with pytest.raises(FileExistsError):
        aortic_wall.write_stiffened_case(root, out, mask, 3.0, record)


def test_the_lumen_launch_option_takes_the_recorded_compliance(tmp_path, monkeypatch):
    root, _ = _case_directory(tmp_path)
    record = {"measured_wall_compliance_ml_per_mmhg": 0.631, "factor": 8.0, "calibration": []}
    out = aortic_wall.write_stiffened_case(
        root, tmp_path / "stiff" / "250", np.zeros(5, bool), 8.0, record
    )
    inputs = first_beat.case_inputs(out, prepared_layout=True)
    monkeypatch.setattr(aortic_wall, "circulation_reference_mmhg", lambda settings: 74.0)
    log = {}
    argv = first_beat.aortic_lumen_argv(SimpleNamespace(), inputs, out / "valves", None, log)
    assert argv == ["--aortic-lumen", "74.0", "0.631"]
    assert log["aortic_lumen"]["stiffening"]["factor"] == 8.0
    assert "calibration" not in log["aortic_lumen"]["stiffening"]
    with pytest.raises(ValueError, match="needs --valves"):
        first_beat.aortic_lumen_argv(SimpleNamespace(), inputs, None, None, {})
    plain, _ = _case_directory(tmp_path / "plain")
    first_beat.prepare_launch_directory(plain)
    with pytest.raises(ValueError, match="recorded aortic wall stiffening"):
        first_beat.aortic_lumen_argv(
            SimpleNamespace(),
            first_beat.case_inputs(plain, prepared_layout=True),
            plain / "valves",
            None,
            {},
        )


def test_a_case_with_segment_geometry_runs_the_wave_lumen_unless_uniform_is_asked(
    tmp_path, monkeypatch
):
    root, _ = _case_directory(tmp_path)
    record = {"measured_wall_compliance_ml_per_mmhg": 0.8, "factor": 9.0, "calibration": []}
    out = aortic_wall.write_stiffened_case(
        root, tmp_path / "stiff" / "250", np.zeros(5, bool), 9.0, record
    )
    inputs = first_beat.case_inputs(out, prepared_layout=True)
    monkeypatch.setattr(aortic_wall, "circulation_reference_mmhg", lambda settings: 74.0)
    plain = first_beat.aortic_lumen_argv(SimpleNamespace(), inputs, out / "valves", None, {})
    assert plain == ["--aortic-lumen", "74.0", "0.8"]  # no geometry: the uniform lumen
    (out / "aortic-wave.npz").write_bytes(b"geometry")
    log = {}
    argv = first_beat.aortic_lumen_argv(SimpleNamespace(), inputs, out / "valves", None, log)
    assert argv[:3] == plain and argv[3] == "--aortic-wave" and argv[4].endswith("aortic-wave.npz")
    assert log["aortic_lumen"]["wave_geometry"]["sha256"]
    uniform = first_beat.aortic_lumen_argv(
        SimpleNamespace(aortic_uniform=True), inputs, out / "valves", None, {}
    )
    assert uniform == plain


# ------------------------------------------------------------------- the factor ladder extension
def _ladder_rows(compliance, converged=lambda factor: True):
    """``measure_rows`` of a wall whose compliance falls as ``compliance(factor)``; ``calls``."""
    calls = []

    def measure_rows(factors):
        calls.append(list(factors))
        return [
            {
                "factor": f,
                "measured": converged(f),
                "compliance_ml_per_mmhg": compliance(f) if converged(f) else None,
            }
            for f in factors
        ]

    return measure_rows, calls


# heart 373: 5.34 mL/mmHg at factor 1 to 0.388 at 16; target 0.3433 (needs about 18)


def _373(factor):
    return 5.34 * factor**-0.896


LADDER = (1.0, 2.0, 4.0, 8.0, 12.0, 16.0)


def test_a_target_bracketed_by_the_declared_ladder_takes_the_plain_path():
    from cardioforger.components import aortic_lumen_calibration as calibration

    measure_rows, calls = _ladder_rows(_373)
    rows, ladder = aortic_wall.bracket_target(measure_rows, LADDER, 0.6)
    assert calls == [list(LADDER)]  # one measurement of exactly the declared factors
    assert [r["factor"] for r in rows] == list(LADDER)
    assert ladder["added_factors"] == [] and ladder["declared_factors"] == list(LADDER)
    plain = [r for r in _ladder_rows(_373)[0](list(LADDER))]
    assert rows == plain
    assert calibration.choose_factor(rows, 0.6) == calibration.choose_factor(plain, 0.6)


def test_a_target_beyond_the_ladder_extends_by_one_and_a_half_and_stops_at_the_bracket():
    from cardioforger.components import aortic_lumen_calibration as calibration

    assert _373(16.0) > 0.3433 > _373(24.0)
    measure_rows, calls = _ladder_rows(_373)
    rows, ladder = aortic_wall.bracket_target(measure_rows, LADDER, 0.3433)
    assert calls == [list(LADDER), [24.0]]  # 16 x 1.5, and nothing beyond the bracket (36)
    assert ladder["added_factors"] == [24.0]
    assert ladder["factors_measured"] == [*LADDER, 24.0]
    assert 16.0 < calibration.choose_factor(rows, 0.3433) < 24.0


def test_the_extension_goes_on_point_by_point_up_to_the_bound():
    measure_rows, calls = _ladder_rows(_373)
    _, ladder = aortic_wall.bracket_target(measure_rows, LADDER, _373(30.0))
    assert calls == [list(LADDER), [24.0], [36.0]]
    assert ladder["added_factors"] == [24.0, 36.0]
    # three points at most: 24, 36, 54; a target below that is refused with the numbers
    measure_rows, calls = _ladder_rows(_373)
    with pytest.raises(aortic_wall.AorticWallLadderError, match="at most 3 points") as caught:
        aortic_wall.bracket_target(measure_rows, LADDER, _373(60.0))
    assert calls == [list(LADDER), [24.0], [36.0], [54.0]]
    assert caught.value.gate == "wall_ladder_not_bracketed"
    assert caught.value.numbers["added_factors"] == [24.0, 36.0, 54.0]
    assert caught.value.numbers["last_factor"] == 54.0
    assert caught.value.numbers["declared_factors"] == list(LADDER)


def test_a_point_that_does_not_converge_while_extending_is_a_refusal_with_the_numbers():
    measure_rows, calls = _ladder_rows(_373, converged=lambda f: f < 30)
    with pytest.raises(aortic_wall.AorticWallLadderError, match="did not converge") as caught:
        aortic_wall.bracket_target(measure_rows, LADDER, _373(40.0))
    assert calls == [list(LADDER), [24.0], [36.0]]
    assert caught.value.gate == "wall_ladder_row_not_converged"
    assert caught.value.numbers["not_converged_factor"] == 36.0
    assert caught.value.numbers["added_factors"] == [24.0, 36.0]


def test_a_target_above_the_first_point_is_not_extended():
    from cardioforger.components import aortic_lumen_calibration as calibration

    measure_rows, calls = _ladder_rows(_373)
    rows, ladder = aortic_wall.bracket_target(measure_rows, LADDER, 9.0)
    assert calls == [list(LADDER)] and ladder["added_factors"] == []
    with pytest.raises(ValueError, match="not bracketed"):
        calibration.choose_factor(rows, 9.0)
