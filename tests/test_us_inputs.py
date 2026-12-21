import argparse

import numpy as np
import pytest
import torch
from beat_record_support import write_case_run, write_run
from test_imaging_native_arterial_lumens import root_fixture
from test_imaging_us import us_mesh, write_case

from cardioforger.imaging import inputs
from cardioforger.imaging.materials import default_config_path, load_role_assignment


def fixture(tmp_path, *, native=False, chunk_steps=100):
    if native:
        parts, points, surfaces = root_fixture()
        cells, labels = parts.cells.numpy(), parts.labels.numpy().copy()
        labels[:2] = [41, 42]
    else:
        points, cells, labels, surfaces = us_mesh()
    case = tmp_path / "case"
    write_case(case, points, cells, labels, surfaces)
    path = case / "case.npz"
    with np.load(path) as saved:
        arrays = {name: saved[name].copy() for name in saved.files}
    arrays["basis"][:] = np.eye(3)
    arrays["gradient"][:] = np.arange(12).reshape(4, 3)
    np.savez(path, **arrays)
    run = write_case_run(
        tmp_path / "run",
        case,
        [{"time_s": t, "position": points} for t in (0.0, 0.01, 0.02)],
        chunk_steps=chunk_steps,
    )
    roles = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))
    return case, run, roles


def test_current_mesh_owns_native_roots_labels_and_matching_fibre_arrays(tmp_path):
    case_path, run, roles = fixture(tmp_path, native=True)
    case, record, parts = inputs.load_inputs(run, case_path, roles, "cpu")
    assert record.layout == "unified" and parts.native_arterial_lumens
    assert {40, 41, 42} <= set(parts.labels.tolist())
    np.testing.assert_array_equal(parts.cells, record.static.mesh["cells"])
    torch.testing.assert_close(parts.fibre_reference, case.basis[:, :, 0])
    torch.testing.assert_close(parts.reference_gradient, case.gradient)


def test_changed_fibres_are_loaded_without_file_checksum_rejection(tmp_path):
    case, run, roles = fixture(tmp_path)
    path = case / "case.npz"
    with np.load(path) as saved:
        arrays = {name: saved[name].copy() for name in saved.files}
    arrays["basis"][:, :, 0] = [0, 1, 0]
    np.savez(path, **arrays)
    loaded, _, _ = inputs.load_inputs(run, case, roles, "cpu")
    np.testing.assert_array_equal(loaded.basis[:, :, 0], arrays["basis"][:, :, 0])


def test_frame_directory_is_rejected(tmp_path):
    case, _run, _ = fixture(tmp_path)
    legacy = tmp_path / "old"
    legacy.mkdir()
    np.savez(legacy / "frame-000000.npz", time_s=0.0, position=np.zeros((4, 3)))
    with pytest.raises(FileNotFoundError, match="beat-manifest"):
        inputs.open_record(legacy, case)


def test_unified_record_without_mesh_cannot_fall_back_to_case(tmp_path):
    case, _run, _ = fixture(tmp_path)
    run = write_run(tmp_path / "incomplete", [{"time_s": 0.0, "position": np.zeros((4, 3))}])
    with pytest.raises(ValueError, match="complete mesh"):
        inputs.open_record(run, case)


def test_record_surface_change_is_rejected_even_if_cells_still_match(tmp_path):
    case, run, roles = fixture(tmp_path)
    record = inputs.open_record(run, case)
    record.static.mesh["triangles"][0] = record.static.mesh["triangles"][1]
    with pytest.raises(ValueError, match="surfaces differ"):
        inputs.load_inputs(record, case, roles, "cpu")


def test_us_parser_has_no_legacy_layout_or_registration_options():
    parser = argparse.ArgumentParser()
    inputs.add_input_arguments(parser)
    assert "record_layout" not in vars(parser.parse_args([]))
    for option in (
        "--record-layout",
        "--shell-run",
        "--shell-valve-directory",
        "--shell-initial-state",
    ):
        with pytest.raises(SystemExit):
            parser.parse_args([option, "legacy"])
