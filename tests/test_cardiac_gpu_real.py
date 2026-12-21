"""Fast, independent regression on the complete Karlsruhe mechanical mesh.

The external fixture contains an upstream CPU solution, never a GPU-generated
golden. Set CARDIOFORGER_FIXTURE to enable this integration test explicitly.
"""

import os
import time
from pathlib import Path

import numpy as np
import pytest


def test_real_heart_one_pressure_step():
    _real_heart_one_pressure_step("CARDIOFORGER_FIXTURE", preloaded=False)


def test_preloaded_real_heart_one_pressure_step():
    _real_heart_one_pressure_step("CARDIOFORGER_PRELOAD_FIXTURE", preloaded=True)


def _real_heart_one_pressure_step(variable, *, preloaded):
    fixture = os.environ.get(variable)
    if not fixture:
        pytest.skip(f"set {variable} to the prepared independent real-heart CPU reference")
    started = time.perf_counter()
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.fail("the explicitly requested real-heart regression requires CUDA")
    from cardioforger.core.case import load_case
    from cardioforger.mechanics.fem import Mechanics

    case = load_case(Path(fixture), device="cuda:0")
    assert bool(case.metadata.get("loaded_unloaded_state", False)) is preloaded
    assert case.nodes.shape == (32505, 3)
    assert case.cells.shape == (128976, 4)
    solver = Mechanics(case)
    state = solver.initial_state()
    result = solver.step(state, dt=0.001, pressure_pa={131: 1000.0})
    torch.cuda.synchronize()
    actual = result.position.detach().cpu().numpy()
    golden = np.load(Path(fixture) / "reference.npz")
    displacement = actual - golden["initial"]
    expected = golden["position"] - golden["initial"]
    assert np.linalg.norm(expected) > 1e-6, "reference must exercise nonzero mechanics"
    assert np.linalg.norm(displacement - expected) / np.linalg.norm(expected) < 0.005
    assert np.max(np.abs(actual - golden["position"])) < 2e-8
    assert result.relative_residual < 1e-7
    assert result.minimum_jacobian > 0
    elapsed = time.perf_counter() - started
    assert elapsed < 60, f"real-heart development regression exceeded one minute: {elapsed:.2f}s"
