"""Multi-peak fat as a steady-state multiplier: identity, table values, sources, block, lookup."""

import json
from importlib.resources import files

import pytest
import torch

from cardioforger.imaging.mr.fat_spectrum import (
    MAX_RATIO,
    FatMultiplier,
    load_fat_spectrum,
    spectrum_echoes,
)
from cardioforger.imaging.mr.protocol import MRFatSpectrum, MRProtocol

FAT = (0.9, 260.0, 70.0, -3.4)
TRIGLYCERIDE = "mr_fat_spectrum_triglyceride.json"
SIXPEAK = "mr_fat_spectrum_sixpeak_unverified.json"


def _slab_scale():
    w = (torch.arange(8, dtype=torch.float64) + 0.5) / 8 - 0.5
    return 0.9 * torch.cos(torch.pi * w) ** 2  # the protocol's cos^2 slab, B1 0.9


def _slab_echo(spectrum, tr_ms):
    scale = _slab_scale()
    net, single = spectrum_echoes(
        spectrum, FAT, field_t=1.5, frequency_b0=torch.zeros(8, dtype=torch.float64),
        scale=scale, flip_deg=60.0, tr_s=tr_ms * 1e-3, te_s=tr_ms * 0.5e-3,
    )  # fmt: skip
    return net.mean().abs().item(), single.mean().abs().item()


def _write(tmp_path, components, **extra):
    document = json.loads((files("cardioforger.imaging") / "configs" / TRIGLYCERIDE).read_text())
    document["components"] = components
    document.update(extra)
    path = tmp_path / "spectrum.json"
    path.write_text(json.dumps(document))
    return path


def _component(shift, amplitude):
    return {
        "shift_ppm": shift, "shift_source": "test", "amplitude": amplitude,
        "amplitude_source": "test", "t2_ms": None, "t2_source": "test",
    }  # fmt: skip


def test_single_component_at_the_material_shift_reproduces_the_single_peak_exactly(tmp_path):
    path = _write(tmp_path, [_component(-3.4, 1.0)])
    spectrum = load_fat_spectrum(path)
    multiplier = FatMultiplier(
        spectrum, FAT, field_t=1.5, flip_deg=60.0, tr_s=2.8e-3, te_s=1.4e-3,
        frequency_range_hz=(-300.0, 300.0), scale_max=1.5, device="cpu",
    )  # fmt: skip
    frequency = torch.linspace(-200, 200, 37)[:, None].expand(37, 9)
    scale = torch.linspace(0.05, 1.3, 9)[None, :].expand(37, 9)
    assert torch.allclose(multiplier(frequency, scale), torch.ones(37, 9), atol=1e-5)
    assert multiplier.neglected_phase_deg < 1e-6


def test_table_values_at_both_timings():
    spectrum = load_fat_spectrum(TRIGLYCERIDE)
    net28, single28 = _slab_echo(spectrum, 2.8)
    net16, single16 = _slab_echo(spectrum, 1.6)
    assert single28 == pytest.approx(0.154, abs=0.002)
    assert single16 == pytest.approx(0.162, abs=0.002)
    assert net28 == pytest.approx(0.085, abs=0.003)  # about 0.55 of the single peak
    assert net16 == pytest.approx(0.160, abs=0.003)  # TR 1.6 ms: unchanged within 2 percent
    assert net16 / single16 == pytest.approx(1.0, abs=0.02)
    six28, _ = _slab_echo(load_fat_spectrum(SIXPEAK), 2.8)
    assert six28 == pytest.approx(0.094, abs=0.003)


def test_water_fraction_and_t2_are_parameters_of_the_same_spectrum():
    base = load_fat_spectrum(TRIGLYCERIDE)
    wet = load_fat_spectrum(TRIGLYCERIDE, water_fraction=0.15)
    long_t2 = load_fat_spectrum(TRIGLYCERIDE, t2_ms=130.0)
    assert _slab_echo(wet, 2.8)[0] < _slab_echo(base, 2.8)[0]
    assert _slab_echo(long_t2, 2.8)[0] > _slab_echo(base, 2.8)[0]
    assert len({base.identity, wet.identity, long_t2.identity}) == 3
    assert load_fat_spectrum(TRIGLYCERIDE).identity == base.identity


def test_every_number_needs_a_source_and_amplitudes_must_sum_to_one(tmp_path):
    good = _component(-3.4, 1.0)
    missing = dict(good)
    del missing["shift_source"]
    with pytest.raises(ValueError, match="shift_source"):
        load_fat_spectrum(_write(tmp_path, [missing]))
    empty = dict(good, amplitude_source=" ")
    with pytest.raises(ValueError, match="amplitude_source"):
        load_fat_spectrum(_write(tmp_path, [empty]))
    with pytest.raises(ValueError, match="sum to 1"):
        load_fat_spectrum(_write(tmp_path, [_component(-3.4, 0.5)]))
    record = load_fat_spectrum(TRIGLYCERIDE).record
    assert record["identity_sha256"] and record["sources"]
    assert "unverified" in " ".join(load_fat_spectrum(SIXPEAK).record["sources"]).lower()


def test_lookup_matches_the_direct_evaluation_and_is_clamped():
    spectrum = load_fat_spectrum(TRIGLYCERIDE)
    multiplier = FatMultiplier(
        spectrum, FAT, field_t=1.5, flip_deg=60.0, tr_s=2.8e-3, te_s=1.4e-3,
        frequency_range_hz=(-400.0, 400.0), scale_max=1.5, device="cpu",
    )  # fmt: skip
    f = torch.tensor([[-35.0, 7.0, 25.0, 120.0]])
    s = torch.tensor([[0.8, 0.45, 0.9, 0.7]])
    direct_net, direct_single = spectrum_echoes(
        spectrum, FAT, field_t=1.5, frequency_b0=f.double(), scale=s.double(),
        flip_deg=60.0, tr_s=2.8e-3, te_s=1.4e-3,
    )  # fmt: skip
    expected = (direct_net.abs() / direct_single.abs()).clamp(max=MAX_RATIO)
    assert torch.allclose(multiplier(f, s), expected.float(), rtol=0.05, atol=0.02)
    ratio = multiplier(torch.linspace(-400, 400, 801)[:, None], torch.full((801, 1), 0.9))
    assert float(ratio.max()) <= MAX_RATIO + 1e-6
    assert torch.allclose(multiplier(torch.zeros(3), torch.zeros(3)), torch.ones(3))  # no flip


def _protocol_dict():
    path = files("cardioforger.imaging") / "configs" / "mr_cine_default.json"
    values = json.loads(path.read_text())
    values.pop("pulmonary")
    return values


def test_block_round_trips_default_identity_is_unchanged_and_chemical_shift_is_required():
    base = MRProtocol.from_dict(_protocol_dict())
    assert "fat_spectrum" not in base.to_dict()
    values = _protocol_dict()
    values["fat_spectrum"] = {"config": TRIGLYCERIDE, "water_fraction": 0.1}
    block = MRProtocol.from_dict(values)
    assert block.fat_spectrum == MRFatSpectrum(TRIGLYCERIDE, 0.1, None)
    assert MRProtocol.from_dict(block.to_dict()) == block
    assert block.identity() != base.identity()
    values["chemical_shift"] = {"enabled": False}
    with pytest.raises(ValueError, match="chemical_shift"):
        MRProtocol.from_dict(values)
    values = _protocol_dict()
    values.pop("cine_history")
    values["fat_spectrum"] = {"config": TRIGLYCERIDE}
    with pytest.raises(ValueError):
        MRProtocol.from_dict(values)
