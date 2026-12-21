"""End-to-end independent CPU parity on both complete real meshes."""

import os
import time
from pathlib import Path

import numpy as np
import pytest


def test_full_coupled_real_heart_under_one_minute(record_property):
    reference = os.environ.get("CARDIOFORGER_FULL_REFERENCE")
    if not reference:
        pytest.skip("set CARDIOFORGER_FULL_REFERENCE to upstream IV_vtu output")
    started = time.perf_counter()
    import meshio
    import torch

    from cardioforger.core.case import load_case
    from cardioforger.coupling.coupled import CoupledHeart
    from cardioforger.coupling.mapping import load_ep_mapping
    from cardioforger.electrical.electrophysiology import Electrophysiology

    if not torch.cuda.is_available():
        pytest.fail("explicit real-heart integration requires CUDA")
    work = Path(os.environ.get("CARDIAC_UPSTREAM_WORK", "/tmp/karlsruhe-mechanics/work"))
    heart = CoupledHeart(
        load_case(work / "gpu-full-case"),
        Electrophysiology.from_prepared(
            os.environ.get("CARDIAC_EP_CASE", "/tmp/karlsruhe-ep-prepared")
        ),
        load_ep_mapping(work / "gpu-mapping"),
        work / "JPhys/settings/ultrasound_IV.xml",
    )
    heart.enable_feedback(os.environ.get("CARDIAC_FEEDBACK_CASE", "/tmp/karlsruhe-ep-feedback"))
    state = heart.initial_state()
    assert (heart.startup_diagnostics[:, 0] < 1e-7).all().item()
    assert (heart.startup_diagnostics[:, 1] > 0).all().item()
    errors = []
    for step in range(3):
        if step:
            state = heart.step(state)
        cpu = meshio.read(Path(reference) / f"IV.{step}.vtu")
        ids = cpu.point_data["PointID"].reshape(-1).astype(int)
        expected = cpu.points[np.argsort(ids)].astype(float)
        actual = state.mechanics.position.detach().cpu().numpy()
        maximum = float(np.abs(actual - expected).max())
        assert maximum < 2.5e-8, f"CPU/GPU position mismatch at {step} ms: {maximum} m"
        cell_ids = cpu.cell_data["CellID"][0].reshape(-1).astype(int)
        expected_stress = cpu.cell_data["ActiveStress"][0][np.argsort(cell_ids)].reshape(-1)
        actual_stress = (
            (state.activation.values[:, 9] * heart.activation.tmax * heart.activation.active)
            .detach()
            .cpu()
            .numpy()
        )
        assert (
            np.linalg.norm(actual_stress - expected_stress) / np.linalg.norm(expected_stress) < 5e-6
        )
        errors.append(maximum)
    assert heart.electrical.steps == 201
    assert heart.electrical.requested_steps == 200
    assert state.damping_factor == 0.45
    assert heart.last_diagnostics[2].item() < 1e-7
    # Source accepts this pressure-relaxed state AFTER volume convergence.
    assert 0.15 < heart.postdamping_volume_mismatch.item() < 0.16
    assert heart.feedback.assembler.reference_invalid_elements.count_nonzero().item() == 0
    assert heart.feedback.assembler.invalid_elements.count_nonzero().item() == 0
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    record_property("seconds", elapsed)
    record_property("maximum_position_errors_m", errors)
    record_property("coupling_residual_history", heart.last_coupling_residuals.cpu().tolist())
    assert elapsed < 60, f"full real-heart development regression took {elapsed:.2f} seconds"
