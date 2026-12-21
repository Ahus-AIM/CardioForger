"""Phase-encode wrap-around: exact fold, static steady state, protocol block and row addition."""

import json
from importlib.resources import files

import numpy as np
import pytest
import torch
from test_mr_cine_history_acquisition import fixture, single_pulse_schedule

from cardioforger.imaging.mr.cine_history_acquisition import acquire_cine_history
from cardioforger.imaging.mr.cine_spin_history import rf_rotate
from cardioforger.imaging.mr.phase_fold import steady_state_echo, strip_grid
from cardioforger.imaging.mr.protocol import MRPhaseFold, MRProtocol
from cardioforger.imaging.mr.tensor_flow import _relax
from cardioforger.imaging.volume import VoxelGrid


def _driven_echo(t1, t2, df, flip, scale, tr_s, te_s, pulses=6000):
    """Independent reference: run the RF train pulse by pulse and read the TE echo."""
    state = torch.zeros(3, dtype=torch.float64)
    state[2] = 1.0
    for i in range(pulses):
        after = rf_rotate(state, flip, scale, pulse_index=i % 2)
        echo = _relax(after, 1.0, t1, t2, te_s * 1e3, df)
        state = _relax(after, 1.0, t1, t2, tr_s * 1e3, df)
    sign = 1 if (pulses - 1) % 2 == 0 else -1
    return torch.complex(-sign * echo[1], sign * echo[0])


@pytest.mark.parametrize(
    ("t1", "t2", "df", "flip", "scale"),
    [
        (1030.0, 40.0, 0.0, 60.0, 0.9),
        (260.0, 70.0, -150.0, 60.0, 0.9),
        (1441.0, 290.0, 120.0, 60.0, 0.5),
    ],
)
def test_static_steady_state_is_the_limit_of_the_rf_train(t1, t2, df, flip, scale):
    tr, te = 1.6e-3, 0.8e-3
    got = steady_state_echo(
        torch.tensor(0.8, dtype=torch.float64),
        torch.tensor(t1),
        torch.tensor(t2),
        torch.tensor(df),
        flip,
        torch.tensor(scale),
        tr,
        te,
    )
    expected = 0.8 * _driven_echo(
        torch.tensor(t1, dtype=torch.float64),
        torch.tensor(t2, dtype=torch.float64),
        torch.tensor(df, dtype=torch.float64),
        flip,
        torch.tensor(scale, dtype=torch.float64),
        tr,
        te,
    )
    # a 6000 pulse train (9.6 s) has long settled for these T1 (alternating odd/even parity
    # of the last pulse gives the demodulated signal the same sign convention)
    assert abs(got - expected) < 1e-4 * max(1.0, abs(expected))


def test_off_resonance_bands_in_the_strip_signal():
    freq = torch.linspace(-400, 400, 801, dtype=torch.float64)
    one = torch.ones_like(freq)
    s = steady_state_echo(one, 1030 * one, 40 * one, freq, 60.0, one, 1.6e-3, 0.8e-3).abs()
    assert s[400] > 5 * s[(freq - 312.5).abs().argmin()]  # center bright, null at +-1/(2 TR)


def test_fold_equals_sampled_transform_of_the_extended_object():
    rng = np.random.default_rng(3)
    n = 12
    extended = rng.normal(size=3 * n) + 1j * rng.normal(size=3 * n)  # lattice of 3 FOV copies
    folded = extended[:n] + extended[n : 2 * n] + extended[2 * n :]
    # k-space sampled at dk = 1/FOV (every third sample of the finer transform) is the transform
    # of the folded image: aliasing is exact on the pixel lattice
    big = np.fft.fft(extended)[::3]
    assert np.allclose(np.fft.fft(folded), big)


def test_strip_grids_start_at_the_fov_edge_and_keep_the_scan_cells():
    # phase axis = grid y: the scan grid spans +-0.1 m in y about the plane center (origin 1.0)
    grid = VoxelGrid((0.0, 0.9, 2.0), 0.01, (4, 20, 6))
    upper = strip_grid(grid, 1, 0.1, 0.05, 0.005)
    lower = strip_grid(grid, -1, 0.1, 0.05, 0.005)
    assert upper.shape == lower.shape == (4, 6, 6) and upper.rotation == grid.rotation
    # +: covers phase coordinates 0.045 .. 0.105 from the center (y = 1.0): origin y = 1.045
    assert upper.origin_m == pytest.approx((0.0, 1.045, 2.0))
    # -: covers -0.105 .. -0.045 from the center: origin y = 0.895
    assert lower.origin_m == pytest.approx((0.0, 0.895, 2.0))


def test_static_term_adds_its_row_to_every_acquired_readout():
    bank, protocol, geometry, coords, _ = fixture()
    options = dict(
        geometry=geometry,
        slab_coordinates=coords,
        axes_world=torch.eye(3, dtype=torch.float64),
        schedule=single_pulse_schedule(),
        checkpoint_history=False,
    )
    plain = acquire_cine_history(bank, protocol, **options).acquisition.kspace
    rng = np.random.default_rng(5)
    static = torch.as_tensor(
        rng.normal(size=(1, 8, 8)) + 1j * rng.normal(size=(1, 8, 8)), dtype=torch.complex128
    )
    folded = acquire_cine_history(
        bank, protocol, static_kspace=static, **options
    ).acquisition.kspace
    difference = folded - plain
    row = (5 - 8 // 2) % 8  # the only acquired pulse selects ky index 5
    assert torch.allclose(difference[0, 0, 0, row], static[0, row], atol=1e-12)
    mask = torch.ones(8, dtype=torch.bool)
    mask[row] = False
    assert difference[0, 0, 0, mask].abs().max() == 0


def _protocol_dict():
    path = files("cardioforger.imaging") / "configs" / "mr_cine_default.json"
    values = json.loads(path.read_text())
    values.pop("pulmonary")
    return values


def test_phase_fold_block_round_trips_and_default_identity_is_unchanged():
    base = MRProtocol.from_dict(_protocol_dict())
    assert "phase_fold" not in base.to_dict()  # absent block: identical serialization and hash
    values = _protocol_dict()
    values["phase_fold"] = {"extent_m": 0.06, "sides": [-1, 1]}
    folded = MRProtocol.from_dict(values)
    assert folded.phase_fold == MRPhaseFold(0.06, (-1, 1))
    assert MRProtocol.from_dict(folded.to_dict()) == folded
    assert folded.identity() != base.identity()
    values["phase_fold"] = {"extent_m": 0.06, "sides": [2]}
    with pytest.raises(ValueError):
        MRProtocol.from_dict(values)
    values = _protocol_dict()
    values.pop("cine_history")
    values["phase_fold"] = {"extent_m": 0.06, "sides": [1]}
    with pytest.raises(ValueError):
        MRProtocol.from_dict(values)


def test_steady_state_equals_the_history_of_static_spins_at_the_readout():
    """The strip signal is the long-time limit of the very history that fills the FOV."""
    from dataclasses import replace

    from cardioforger.imaging.mr.cine_schedule import SegmentedCineSchedule
    from cardioforger.imaging.mr.cine_spin_history import SpinSource

    bank, protocol, geometry, coords, points = fixture()
    source = bank.sources
    one = torch.ones_like(source.pd)
    frequency, scale = 37.0, 0.8
    static = SpinSource(
        source.pd, one * 900, one * 80, one * frequency, source.velocity_m_s, one * scale
    )
    bank = replace(bank, sources=static)
    tr, te, pulses = 3.0e-3, 1.5e-3, 1200
    rf = tr * np.arange(pulses)
    ky = np.full(pulses, -1)
    ky[-1] = 4  # ky index 4 is the k-space center row of an 8-line matrix
    schedule = SegmentedCineSchedule(
        rf, rf + te, rf + te + 0.004, np.zeros(pulses, int), ky, np.zeros(pulses, int),
        0.048, 0.004, 0, 1, 8, 1,
    )  # fmt: skip
    result = acquire_cine_history(
        bank,
        protocol,
        geometry=geometry,
        slab_coordinates=coords,
        axes_world=torch.eye(3, dtype=torch.float64),
        schedule=schedule,
        checkpoint_history=False,
    )
    # the last pulse has index 1199 (odd): its demodulated signal equals the even-pulse steady state
    echo = steady_state_echo(
        torch.ones((), dtype=torch.float64), torch.tensor(900.0), torch.tensor(80.0),
        torch.tensor(frequency), protocol.flip_deg, torch.tensor(scale), tr, te,
    )  # fmt: skip
    # image = pd (at the pixel positions) x steady-state echo; the DC sample of its ortho DFT
    image_pd = 1 + 30 * points[0, ..., 0] + 20 * points[0, ..., 1]
    expected = (image_pd * echo).sum() / 8
    actual = result.acquisition.kspace[0, 0, 0, 0, 0]
    assert abs(actual - expected) < 2e-3 * abs(expected)
