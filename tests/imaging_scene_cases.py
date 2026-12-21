"""Synthetic end-to-end cases (CT, MR, ultrasound command lines) for the scene-layer tests.

Every builder writes a case and frames below ``tmp_path`` and returns the argument list of the
command without ``--scene`` and the output directory; the tests append the scene option.
"""

import json
from pathlib import Path

import numpy as np
from beat_record_support import write_case_run
from imaging_support import cube_mesh, make_parts
from test_imaging_mr import BOUNDS, protocol_values
from test_imaging_us import small_protocol, us_mesh, write_case

from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.us.protocol import USSurfaces

SCENE_SPEC = {
    "schema": 1,
    "provenance": "synthetic test spec with layers thick enough for a 4 mm raster",
    "fat_base_m": 0.008,
    "fat_av_groove_m": 0.008,
    "fat_iv_groove_m": 0.008,
    "av_groove_sigma_m": 0.005,
    "iv_groove_sigma_m": 0.005,
    "av_locus_offset_m": 0.0,
    "fluid_m": 0.004,
    "shell_m": 0.004,
    "connective_m": 0.0,
}
ROLES = str(default_config_path("roles_karlsruhe_default.json"))


def write_scene(tmp_path):
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(SCENE_SPEC))
    return path


def _cube_case(tmp_path, size_m):
    points, cells, _ = cube_mesh(2, size_m, origin=(-size_m / 2,) * 3)
    parts, positions = make_parts(points, cells, np.full(len(cells), 30))
    surfaces = {
        sid: parts.cavity_triangles[name].numpy()
        for sid, name in ((131, "LV"), (132, "RA"), (130, "RV"), (133, "LA"))
    }
    write_case(tmp_path / "case", positions, cells, np.full(len(cells), 30), surfaces)
    return positions


def ct_command(tmp_path, name="ct"):
    positions = _cube_case(tmp_path, 0.02)
    run = write_case_run(
        tmp_path / "run",
        tmp_path / "case",
        [{"time_s": k * 0.01, "position": positions} for k in range(6)],
    )
    acq = json.loads(default_config_path("ct_acquisition_default.json").read_text())
    acq.update(
        detector_rows=8,
        detector_cols=16,
        detector_pitch_m=[0.008, 0.008],
        projections=6,
        rotation_time_s=0.06,
        start_time_s=0.0,
        photons_per_ray=1e5,
    )
    (tmp_path / "acq.json").write_text(json.dumps(acq))
    out = tmp_path / name
    args = [
        "render-ct", str(run), "--case", str(tmp_path / "case"), "--roles", ROLES,
        "--materials", str(default_config_path("ct_materials_default.json")),
        "--acquisition", str(tmp_path / "acq.json"), "--output", str(out), "--device", "cpu",
        "--spacing-m", "0.004", "--bounds-m", "-0.03", "-0.03", "-0.03", "0.03", "0.03", "0.03",
        "--seed", "1",
    ]  # fmt: skip
    return args, out


def mr_command(tmp_path, name="mr"):
    positions = _cube_case(tmp_path, 0.04)
    run = write_case_run(
        tmp_path / "run",
        tmp_path / "case",
        [{"time_s": k * 0.004, "position": positions} for k in range(9)],
    )
    (tmp_path / "protocol.json").write_text(json.dumps(protocol_values(noise_relative=0.05)))
    out = tmp_path / name
    args = [
        "render-mr", str(run), "--case", str(tmp_path / "case"), "--roles", ROLES,
        "--materials", str(default_config_path("mr_materials_default.json")),
        "--protocol", str(tmp_path / "protocol.json"), "--output", str(out), "--device", "cpu",
        "--spacing-m", "0.002", "--bounds-m", *map(str, (*BOUNDS[0], *BOUNDS[1])), "--seed", "1",
    ]  # fmt: skip
    return args, out


def us_command(tmp_path, name="us"):
    positions, cells, labels, surfaces = us_mesh()
    write_case(tmp_path / "case", positions, cells, labels, surfaces)
    run = write_case_run(
        tmp_path / "run",
        tmp_path / "case",
        [{"time_s": k * 0.002, "position": positions} for k in range(5)],
    )
    values = small_protocol().to_dict()
    values["probe"] = {
        "origin_m": [0.04, 0.04, -0.01],
        "axis": [0, 0, 1],
        "lateral_axis": [1, 0, 0],
    }
    values["surfaces"] = USSurfaces(
        enabled=True, density_per_mm2=0.5, interface_gain=20.0
    ).to_dict()
    (tmp_path / "protocol.json").write_text(json.dumps(values))
    out = tmp_path / name
    args = [
        "render-us", str(run), "--case", str(tmp_path / "case"), "--roles", ROLES,
        "--materials", str(default_config_path("acoustic_materials_default.json")),
        "--protocol", str(tmp_path / "protocol.json"), "--output", str(out), "--device", "cpu",
        "--seed", "1", "--end-time", "0.0081",
    ]  # fmt: skip
    return args, out


COMMANDS = {"ct": ct_command, "mr": mr_command, "us": us_command}
OUTPUTS = {
    "ct": (("reconstruction.npz", "hu"), ("projections.npz", "projections")),
    "mr": (("cine.npz", "magnitude"), ("kspace.npz", "kspace")),
    "us": (("bmode.npz", "frames"), ("envelope.npz", "envelope")),
}


REFERENCES = json.loads(Path(__file__).with_name("imaging_cli_references.json").read_text())


def output_summary(kind, out):
    """Mean, std and percentiles of the main outputs; magnitude for complex data."""
    summary = {}
    for file, key in OUTPUTS[kind]:
        values = np.load(out / file)[key]
        values = np.abs(values) if np.iscomplexobj(values) else values
        values = np.asarray(values, dtype=np.float64)
        percentiles = np.percentile(values, [1, 25, 50, 75, 99])
        summary[f"{file}:{key}"] = [
            float(values.mean()),
            float(values.std()),
            *map(float, percentiles),
        ]
    return summary


def summaries_close(first, second, tolerance=1e-3):
    """Every number within ``tolerance`` of the array's spread: far below any scene effect."""
    return first.keys() == second.keys() and all(
        np.abs(np.subtract(first[key], second[key])).max() <= tolerance * first[key][1]
        for key in first
    )
