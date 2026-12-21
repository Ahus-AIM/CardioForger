"""End-to-end same-output checks for native and combined imaging execution."""

import json

import numpy as np
import pytest
import torch
from imaging_support import devices
from test_imaging_settings import request

from cardioforger.imaging import cli
from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.runner import engine_args, run
from cardioforger.imaging.session import ImagingSession, current_session
from cardioforger.imaging.settings import resolve
from cardioforger.imaging.us import cli as us_cli


def multimodal_request(tmp_path):
    path, raw = request(tmp_path)
    acquisition = json.loads(default_config_path("ct_acquisition_default.json").read_text())
    acquisition.update(
        projections=4,
        detector_rows=3,
        detector_cols=7,
        detector_pitch_m=[0.02, 0.02],
        rotation_time_s=0.02,
        start_time_s=0,
    )
    (tmp_path / "ct.json").write_text(json.dumps(acquisition))
    protocol = json.loads(default_config_path("mr_bssfp_cine_default_reference.json").read_text())
    protocol.update(
        matrix=[8, 8],
        phases=1,
        phase_duration_s=0.02,
        start_time_s=0,
        slice_subsamples=2,
        views_per_segment=8,
        plane={"center_m": [0.04, 0.04, 0.04], "normal": [0, 1, 0], "readout_axis": [1, 0, 0]},
    )
    (tmp_path / "mr.json").write_text(json.dumps(protocol))
    raster = {"spacing_m": 0.02, "bounds_m": [-0.02, -0.02, -0.02, 0.12, 0.12, 0.12]}
    for kind in ("ct", "mr"):
        raw["jobs"].append(
            {
                "id": kind,
                "modality": kind,
                "seed": 7,
                "raster": raster,
                "acquisition" if kind == "ct" else "protocol": str(tmp_path / f"{kind}.json"),
                "materials": str(default_config_path(f"{kind}_materials_default.json")),
                "output": {"previews": False},
            }
        )
    raw["jobs"][0]["output"] = {"previews": False}
    path.write_text(json.dumps(raw))
    return path


@pytest.mark.parametrize("device", devices())
def test_combined_matches_standalone_and_loads_case_once(tmp_path, device):
    resolved = resolve(multimodal_request(tmp_path), device=device)
    actual = run(resolved)
    assert actual.manifest["status"] == "complete"
    assert actual.manifest["session"]["input_loads"] == 1
    assert current_session() is None
    for job in resolved.jobs:
        args = engine_args(resolved.document, job, actual.output)
        candidate = args.output
        args.output = tmp_path / "reference" / job["id"]
        execute = {"ct": cli.run, "mr": cli.run_mr, "us": us_cli.run}[job["modality"]]
        execute(args)
        for filename in candidate.glob("*.npz"):
            with np.load(filename) as a, np.load(args.output / filename.name) as b:
                assert set(a.files) == set(b.files)
                for key in a.files:
                    if (
                        device.startswith("cuda")
                        and job["modality"] == "us"
                        and key in ("frames", "envelope", "exposure_reference")
                    ):
                        # 36 unchanged standalone 5090 pairs: max B-mode 6.13e-5,
                        # envelope 1.04e-6, exposure one FP32 ULP. Freeze ~2x
                        # repeat-floor headroom plus a strict global L2 bound.
                        # Evidence: imaging-unification/repeat-floor-extended.json.
                        atol = {"frames": 1.25e-4, "envelope": 2.5e-6, "exposure_reference": 3e-7}[
                            key
                        ]
                        np.testing.assert_allclose(a[key], b[key], rtol=0, atol=atol)
                        delta = np.linalg.norm(a[key].astype(float) - b[key])
                        assert delta <= 1e-5 * np.linalg.norm(b[key])
                    else:
                        np.testing.assert_array_equal(a[key], b[key], err_msg=f"{job['id']}.{key}")
    with pytest.raises(FileExistsError, match="fresh"):
        run(resolved)


def test_input_cache_rejects_source_mutation_and_restores_scope(tmp_path):
    from test_us_inputs import fixture

    from cardioforger.imaging.inputs import load_inputs

    case, record, roles = fixture(tmp_path)
    session = ImagingSession(1024)
    with pytest.raises(ValueError, match="source changed"), session.activate():
        first = load_inputs(record, case, roles, "cpu")
        assert load_inputs(record, case, roles, "cpu") is first
        p = case / "case.npz"
        p.write_bytes(p.read_bytes() + b"changed")
        load_inputs(record, case, roles, "cpu")
    assert current_session() is None


@pytest.mark.parametrize("device", devices())
def test_ct_tensor_job_keeps_live_controls_and_backward(tmp_path, device):
    from cardioforger.imaging.ct.tensor_controls import CTMaterialControls

    path = multimodal_request(tmp_path)
    raw = json.loads(path.read_text())
    raw["jobs"] = [j for j in raw["jobs"] if j["modality"] == "ct"]
    path.write_text(json.dumps(raw))
    hu = torch.tensor(45.0, device=device, dtype=torch.float64, requires_grad=True)
    result = run(
        resolve(path, device=device),
        controls={
            "ct": {
                "material_controls": CTMaterialControls(hu_by_role={"myocardium": hu}),
                "reconstruct": False,
            }
        },
    )
    signal = result.results["ct"].line_integrals
    (gradient,) = torch.autograd.grad(signal.sum(), (hu,))
    assert torch.isfinite(gradient) and gradient.abs() > 0


def test_tensor_us_endpoint_keeps_appearance_control_gradient(tmp_path):
    path, _ = request(tmp_path)
    scale = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    result = run(
        resolve(path), controls={"us": {"exposure_reference": 1.0, "amplitude_scale": scale}}
    )
    value = result.results["us"].envelope.square().sum()
    (gradient,) = torch.autograd.grad(value, (scale,))
    assert torch.isfinite(gradient) and gradient.abs() > 0


def test_job_order_does_not_change_seeded_outputs(tmp_path):
    path = multimodal_request(tmp_path)
    first = run(resolve(path))
    raw = json.loads(path.read_text())
    raw["jobs"].reverse()
    raw["output"]["directory"] = str(tmp_path / "reverse")
    path.write_text(json.dumps(raw))
    second = run(resolve(path))
    for job in raw["jobs"]:
        for filename in (first.output / job["id"]).glob("*.npz"):
            with np.load(filename) as a, np.load(second.output / job["id"] / filename.name) as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key], err_msg=job["id"])
