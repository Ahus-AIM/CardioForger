"""Zipper: narrow-band interference in the receive chain, position and spread by physics."""

import json
from importlib.resources import files

import numpy as np
import pytest
import torch
from test_mr_cine_history_acquisition import fixture, single_pulse_schedule

from cardioforger.imaging.mr.cine_history_acquisition import acquire_cine_history
from cardioforger.imaging.mr.effects import MRRFInterference
from cardioforger.imaging.mr.protocol import MRProtocol
from cardioforger.imaging.mr.rf_interference import interference_rows

NX, NY, READ_S = 32, 32, 0.4e-3
BANDWIDTH_PER_PIXEL = 1 / READ_S  # 2.5 kHz


def _image(spec, echo_times, amplitude_ref=1.0):
    rows = interference_rows(
        spec,
        echo_times,
        nx=NX,
        readout_duration_s=READ_S,
        channels=1,
        sigma=amplitude_ref,
        device="cpu",
    )[0]
    kspace = torch.zeros((NY, NX), dtype=torch.complex64)
    kspace[(torch.arange(NY) - NY // 2) % NY] = rows  # linear order, one line per row
    return torch.fft.ifft2(kspace, norm="ortho").abs()


def test_tone_lands_at_its_frequency_and_stays_there():
    times = 0.0016 * np.arange(NY) * 7 + 0.0008  # arbitrary line times
    for pixel_offset in (0.5, 3.5, -4.5):  # (nx - 1)/2 + offset is then an integer pixel
        spec = MRRFInterference(pixel_offset * BANDWIDTH_PER_PIXEL, 5.0, phase_jitter_rad=0.0)
        image = _image(spec, times)
        column = (NX - 1) / 2 + pixel_offset
        peak_column = int(image.sum(0).argmax())
        assert peak_column == column
        assert image.sum(0)[peak_column] > 0.99 * image.sum()
    # moving the tone by one pixel bandwidth moves the column by one pixel
    a = int(_image(MRRFInterference(2.5 * BANDWIDTH_PER_PIXEL, 5.0), times).sum(0).argmax())
    b = int(_image(MRRFInterference(3.5 * BANDWIDTH_PER_PIXEL, 5.0), times).sum(0).argmax())
    assert b - a == 1


def test_incoherent_source_spreads_along_phase_encode_only():
    times = 0.0016 * np.arange(NY)
    spec = MRRFInterference(4.5 * BANDWIDTH_PER_PIXEL, 10.0, phase_jitter_rad=3.0)
    image = _image(spec, times)
    column = int(image.sum(0).argmax())
    off = torch.ones(NX, dtype=torch.bool)
    off[column] = False
    assert image[:, off].max() < 0.05 * image[:, column].max()  # confined to one readout position
    # the column is filled over (almost) the whole phase direction, not one pixel
    assert (image[:, column] > 0.3 * image[:, column].max()).sum() > NY // 2


def test_amplitude_scales_with_sigma_and_zero_is_exact():
    times = 0.0016 * np.arange(NY)
    small = _image(MRRFInterference(0.0, 1.0), times)
    large = _image(MRRFInterference(0.0, 4.0), times)
    assert torch.allclose(large, 4 * small, rtol=1e-5)
    assert _image(MRRFInterference(0.0, 0.0), times).abs().max() == 0


def test_tone_outside_the_receiver_band_is_filtered():
    spec = MRRFInterference(1.5 * NX * BANDWIDTH_PER_PIXEL, 50.0)
    assert (
        interference_rows(
            spec,
            [0.0, 0.0016],
            nx=NX,
            readout_duration_s=READ_S,
            channels=2,
            sigma=1.0,
            device="cpu",
        )
        .abs()
        .max()
        == 0
    )


def test_added_to_acquired_rows_without_touching_the_rest():
    bank, protocol, geometry, coords, _ = fixture()
    options = dict(
        geometry=geometry,
        slab_coordinates=coords,
        axes_world=torch.eye(3, dtype=torch.float64),
        schedule=single_pulse_schedule(),
        checkpoint_history=False,
        sigma=0.01,
    )
    plain = acquire_cine_history(bank, protocol, **options).acquisition.kspace
    protocol.rf_interference = MRRFInterference(1000.0, 20.0, seed=4)
    result = acquire_cine_history(bank, protocol, **options)
    difference = result.acquisition.kspace - plain
    row = (5 - 8 // 2) % 8
    assert difference[0, 0, 0, row].abs().max() > 0.1  # 20 sigma, sigma = 0.01
    mask = torch.ones(8, dtype=torch.bool)
    mask[row] = False
    assert difference[0, 0, 0, mask].abs().max() == 0
    assert result.metadata["rf_interference"]["frequency_hz"] == 1000.0


def test_block_round_trips_and_is_absent_from_the_default():
    path = files("cardioforger.imaging") / "configs" / "mr_cine_default.json"
    values = json.loads(path.read_text())
    values.pop("pulmonary")
    base = MRProtocol.from_dict(values)
    assert "rf_interference" not in base.to_dict()
    values["rf_interference"] = {"frequency_hz": 5000.0, "amplitude_sigma": 8.0}
    with_zipper = MRProtocol.from_dict(values)
    assert MRProtocol.from_dict(with_zipper.to_dict()) == with_zipper
    values["rf_interference"] = {"frequency_hz": 1.0, "amplitude_sigma": -1.0}
    with pytest.raises(ValueError):
        MRProtocol.from_dict(values)
