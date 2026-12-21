"""Independent Bloch/preparation/flow oracles for the shared event engine."""

import math

import pytest
import torch

from cardioforger.imaging.mr.cine_history_acquisition import PreparedSpinBank
from cardioforger.imaging.mr.cine_spin_history import (
    SpinSource,
    equilibrium,
    grid_positions,
)
from cardioforger.imaging.mr.pulse_execution import execute_shot, rotate
from cardioforger.imaging.mr.pulse_sequence import PulseSequence


def bank_fixture(
    *, velocity=0.0, frequency=0.0, t1=1.0, t2=0.08, dtype=torch.float64, device="cpu"
):
    shape = (3, 3, 15)
    scalar = torch.ones((2, *shape), dtype=dtype, device=device)
    v = torch.zeros((2, 3, *shape), dtype=dtype, device=device)
    if torch.is_tensor(velocity) and velocity.ndim == 1:  # one component per scanner axis
        v[:] = velocity[None, :, None, None, None]
    else:
        v[:, 2] = velocity
    origin = torch.tensor([-0.015, -0.015, -0.075], dtype=dtype, device=device)
    points = grid_positions(shape, origin, 0.01)
    excitation = (points[..., 2].abs() < 0.015).to(dtype)
    source = SpinSource(
        scalar,
        scalar * t1 * 1000,
        scalar * t2 * 1000,
        scalar * frequency,
        v,
        excitation[None].expand_as(scalar),
    )
    bank = PreparedSpinBank(
        torch.tensor([0.0, 1.0], device=device, dtype=torch.float64), source, 1.0, 0.0
    )
    geometry = dict(positions_m=points, origin_m=origin, spacing_m=0.01)
    return bank, geometry


def shot(program, bank, geometry, variant=0, controls=None):
    state = equilibrium(
        bank.sources.pd.shape[1:], device=bank.sources.pd.device, dtype=bank.sources.pd.dtype
    )
    return execute_shot(
        state,
        state.clone(),
        bank=bank,
        program=program,
        variant=program.variants[variant],
        start_s=0.0,
        geometry=geometry,
        axes_world=torch.eye(3, device=state.device, dtype=state.dtype),
        global_excitation=torch.ones_like(state[..., 0]),
        controls=controls,
        checkpoint_history=False,
    )


def test_arbitrary_rf_phase_is_a_rotation_with_live_derivatives():
    state = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    flip = torch.tensor(37.0, dtype=torch.float64, requires_grad=True)
    phase = torch.tensor(23.0, dtype=torch.float64, requires_grad=True)
    m = rotate(state, flip, phase, 1.0)
    torch.testing.assert_close(m.square().sum(), torch.tensor(1.0, dtype=m.dtype))
    expected = torch.stack(
        (
            flip.deg2rad().sin() * phase.deg2rad().sin(),
            -flip.deg2rad().sin() * phase.deg2rad().cos(),
            flip.deg2rad().cos(),
        )
    )
    torch.testing.assert_close(m, expected, rtol=1e-14, atol=1e-14)
    assert all(g.abs() > 0 for g in torch.autograd.grad(m[0], (flip, phase)))


def test_custom_program_uses_events_without_a_named_sequence_dispatch():
    raw = {
        "schema": 1,
        "name": "custom_arbitrary_phase",
        "parameters": {"flip": 42.0, "phase": 31.0, "wait": 0.003},
        "events": [
            {"kind": "rf", "flip_deg": "flip", "phase_deg": "phase", "selective": True},
            {"kind": "evolve", "duration_s": "wait", "gradient_t_m": [0.0, 0.0, 0.0]},
            {"kind": "adc", "phase_deg": "phase"},
        ],
        "variants": [{"name": "first", "parameters": {}}],
    }
    program = PulseSequence.from_dict(raw)
    bank, geometry = bank_fixture()
    _, _, signal = shot(program, bank, geometry)
    expected = math.sin(math.radians(42)) * math.exp(-0.003 / 0.08)
    torch.testing.assert_close(
        signal[1, 1, 7].real, torch.tensor(expected, dtype=torch.float64), rtol=1e-11, atol=1e-12
    )
    assert signal[1, 1, 7].imag.abs() < 1e-12
    raw["parameters"]["ignored"] = 1.0
    with pytest.raises(ValueError, match="Unused pulse parameters"):
        PulseSequence.from_dict(raw)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_event_source_interpolation_does_not_extract_cuda_index_scalars():
    bank, _ = bank_fixture(device="cuda:0", dtype=torch.float32)
    query = torch.tensor(0.423, device="cuda:0", dtype=torch.float64)
    bank.at(query)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        bank.at(query)
    assert not any(
        e.key in ("aten::item", "aten::_local_scalar_dense") for e in profile.key_averages()
    )
