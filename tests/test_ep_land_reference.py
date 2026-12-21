"""Independent upstream trajectory check with CPU mechanics prescribed.

This isolates electrical/activation histories from the mechanical nonlinear
solve. At 2 ms the calcium-driven strong-crossbridge response is still tiny;
this test does not establish long-term calcium or coupled trajectory parity.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def test_cpu_prescribed_positions_ep_land_history():
    reference = os.environ.get("CARDIOFORGER_COUPLED_REFERENCE")
    if not reference:
        pytest.skip("set CARDIOFORGER_COUPLED_REFERENCE to the independent upstream VTU directory")
    if not torch.cuda.is_available():
        pytest.fail("the explicitly requested upstream trajectory test requires CUDA")
    import meshio

    from cardioforger.core.case import load_case
    from cardioforger.coupling.coupled import CoupledHeart
    from cardioforger.coupling.feedback import MechanicalFeedback
    from cardioforger.coupling.mapping import load_ep_mapping
    from cardioforger.electrical.electrophysiology import Electrophysiology
    from cardioforger.mechanics.activation import Land17

    work = Path(os.environ.get("CARDIAC_UPSTREAM_WORK", "/tmp/karlsruhe-mechanics/work"))
    ep_root = os.environ.get("CARDIAC_EP_CASE", "/tmp/karlsruhe-ep-prepared")
    feedback_root = os.environ.get("CARDIAC_FEEDBACK_CASE", "/tmp/karlsruhe-ep-feedback")
    case = load_case(work / "gpu-full-case")
    ep = Electrophysiology.from_prepared(ep_root)
    mapping = load_ep_mapping(work / "gpu-mapping")
    heart = SimpleNamespace(
        case=case,
        electrical=ep,
        mapping=mapping,
        mechanics=SimpleNamespace(basis_inverse=torch.linalg.inv(case.basis)),
    )

    def stretch(position):
        return CoupledHeart.stretch(heart, position)

    heart.stretch = stretch
    feedback = MechanicalFeedback(heart, feedback_root)
    model = Land17(
        case.parameters[:, 10], work / "JPhys/settings/ultrasound_IV.xml", device="cuda:0"
    )
    state = model.initial_state()
    for step in range(3):
        mesh = meshio.read(Path(reference) / f"IV.{step}.vtu")
        cell_ids = mesh.cell_data["CellID"][0].astype(int).ravel()
        fiber_stretch, expected = [np.empty(len(cell_ids)) for _ in range(2)]
        fiber_stretch[cell_ids] = mesh.cell_data["Lambda"][0][:, 0]
        expected[cell_ids] = mesh.cell_data["ActiveStress"][0].ravel()
        points = np.empty_like(mesh.points)
        points[mesh.point_data["PointID"].astype(int).ravel()] = mesh.points
        if step:
            ep.advance(0.001)
        state, actual = model.evaluate(
            state,
            0.001 if step else 0,
            torch.tensor(fiber_stretch, dtype=torch.float64, device="cuda:0"),
            mapping.interpolate(ep.calcium),
        )
        np.testing.assert_allclose(actual.cpu().numpy(), expected, atol=5e-7, rtol=1e-10)
        assert ep.steps == (0, 101, 201)[step]
        feedback.update(ep, torch.tensor(points, dtype=torch.float64, device="cuda:0"))
        assert feedback.assembler.reference_invalid_elements.count_nonzero().item() == 0
        assert feedback.assembler.invalid_elements.count_nonzero().item() == 0
