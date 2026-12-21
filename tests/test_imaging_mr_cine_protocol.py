import dataclasses
import json

import pytest

from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.mr.protocol import CineHistorySpec, MRProtocol, load_protocol


def baseline():
    return load_protocol(default_config_path("mr_bssfp_cine_flow_default.json"))


def history(**changes):
    protocol = baseline()
    return dataclasses.replace(
        protocol,
        flow=None,
        cine_history=CineHistorySpec(),
        phases=20,
        start_time_s=0.004,
        phase_duration_s=0.798 / 20,
        **changes,
    )


def test_history_roundtrip_and_source_period():
    protocol = history()
    restored = MRProtocol.from_dict(protocol.to_dict())
    assert restored == protocol
    assert restored.identity() == protocol.identity()
    assert protocol.phase_duration_s * protocol.phases == pytest.approx(0.798)
    assert protocol.start_time_s == 0.004
    assert protocol.cine_history.lines_per_segment == 10
    assert protocol.cine_history.checkpoint_history is True


def test_optional_history_preserves_legacy_identity():
    protocol = baseline()
    original = protocol.to_dict()
    assert "cine_history" not in original
    assert MRProtocol.from_dict(original).identity() == protocol.identity()
    with pytest.raises(ValueError, match="replaces the legacy flow"):
        dataclasses.replace(protocol, cine_history=CineHistorySpec())


def test_history_rejects_incompatible_sequence_and_short_window():
    with pytest.raises(ValueError, match="requires Eulerian bssfp_flow"):
        history(sequence="bssfp")
    with pytest.raises(ValueError, match="does not fit"):
        dataclasses.replace(history(), phase_duration_s=0.02)


@pytest.mark.parametrize(
    "values",
    [
        {"lines_per_segment": True},
        {"startup_cycles": -1},
        {"source_step_s": 0},
        {"transport_margin_m": -1},
        {"block_pulses": 0},
        {"checkpoint_history": 1},
    ],
)
def test_invalid_history_controls(values):
    with pytest.raises(ValueError):
        CineHistorySpec(**values)


def test_unknown_history_keys_rejected():
    values = history().to_dict()
    values["cine_history"]["unknown"] = 1
    with pytest.raises(ValueError):
        MRProtocol.from_dict(values)


def test_history_acquisition_readout_fits_without_integer_tr_phase_bins():
    from cardioforger.imaging.mr.effects import MRAcquisition

    protocol = history(acquisition=MRAcquisition(readout_duration_ms=1.0))
    assert MRProtocol.from_dict(protocol.to_dict()) == protocol
    with pytest.raises(ValueError, match="readout must fit"):
        dataclasses.replace(protocol, acquisition=MRAcquisition(readout_duration_ms=10.0))


def test_zero_fill_factor_is_declared_and_default_records_are_unchanged():
    plain = history()
    assert plain.cine_history.zero_fill_factor == 1
    assert "zero_fill_factor" not in plain.to_dict()["cine_history"]  # unchanged record
    filled = dataclasses.replace(plain, cine_history=CineHistorySpec(zero_fill_factor=2))
    assert filled.to_dict()["cine_history"]["zero_fill_factor"] == 2
    assert MRProtocol.from_dict(filled.to_dict()) == filled
    assert filled.identity() != plain.identity()
    with pytest.raises(ValueError, match="zero_fill_factor"):
        CineHistorySpec(zero_fill_factor=0)


def test_zero_filled_reconstruction_keeps_samples_intensity_and_the_plain_default():
    import torch

    from cardioforger.imaging.mr.kspace import reconstruct_zero_filled

    generator = torch.Generator().manual_seed(4)
    spectra = torch.complex(
        torch.randn(2, 3, 16, 12, generator=generator),
        torch.randn(2, 3, 16, 12, generator=generator),
    )
    plain = torch.fft.ifft2(spectra, norm="ortho")
    assert torch.equal(reconstruct_zero_filled(spectra, 1), plain)  # bit-identical default
    fine = reconstruct_zero_filled(spectra, 2)
    assert fine.shape == (2, 3, 32, 24)
    # the acquired image samples are reproduced at every second pixel, the mean is unchanged
    torch.testing.assert_close(fine[..., ::2, ::2], plain, atol=1e-5, rtol=0)
    torch.testing.assert_close(fine.mean((-2, -1)), plain.mean((-2, -1)), atol=1e-6, rtol=0)
    # the acquired k-space samples are recovered from the finer image by a centered crop
    back = torch.fft.fftshift(torch.fft.fft2(fine / 2, norm="ortho"), dim=(-2, -1))
    crop = back[..., 8:24, 6:18]
    torch.testing.assert_close(torch.fft.ifftshift(crop, dim=(-2, -1)), spectra, atol=1e-5, rtol=0)
    # padding is symmetric about k = 0: a real image stays real after reconstruction of a
    # conjugate-symmetric spectrum interior (no half-pixel shift)
    image = torch.zeros(16, 12)
    image[5, 4] = 1.0
    peak = reconstruct_zero_filled(torch.fft.fft2(image.to(torch.complex64), norm="ortho"), 2).abs()
    assert divmod(int(peak.argmax()), 24) == (10, 8)


def _clinical_timing():
    import copy
    from importlib import resources

    text = (
        resources.files("cardioforger.imaging") / "configs" / "mr_cine_clinical_timing.json"
    ).read_text()
    values = json.loads(text)
    values["rhythm"] = {  # the block of the realism preset (the contract's)
        "mean_rr_s": None,
        "rr_sd_fraction": 0.03,
        "ectopic_beats": [],
        "ectopic_coupling": 0.6,
        "fixed_until_s": 0.55,
        "gating": "retrospective",
        "window_fraction": 1.0,
        "rejection_window": None,
        "seed": 1,
    }
    return copy.deepcopy(values)


def test_a_declared_phase_duration_replaces_the_clock_and_fits_the_segment_lines():
    from cardioforger.imaging.mr.protocol import MRProtocol
    from cardioforger.imaging.schedules import _declare_phase_duration

    pinned = _clinical_timing()
    default_lines = pinned["cine_history"]["lines_per_segment"]
    # 14 lines of TR 2.8 ms do not fit a 29.9 ms phase: the protocol alone refuses it
    short = {**pinned, "phase_duration_s": 0.0299}
    with pytest.raises(ValueError, match="does not fit within a cine phase"):
        MRProtocol.from_dict(short)
    declared = _clinical_timing()
    _declare_phase_duration(declared, 0.0299, "a4c")
    protocol = MRProtocol.from_dict(declared)
    assert protocol.phase_duration_s == 0.0299 and protocol.cine_history.lines_per_segment == 10
    assert protocol.to_dict()["declared_timing"] == {
        "phase_duration_s": 0.0299,
        "lines_per_segment": 10,
        "pinned_phase_duration_s": 0.0399,
        "fixed_until_s": 0.4122,  # 0.55 x 0.0299 / 0.0399: the same share of the replayed beat
        "pinned_fixed_until_s": 0.55,
    }
    assert protocol.rhythm.fixed_until_s == 0.4122
    # everything else of the protocol is the pinned one
    rest = {
        k: v
        for k, v in protocol.to_dict().items()
        if k not in ("phase_duration_s", "declared_timing")
    }
    original = {
        k: v for k, v in MRProtocol.from_dict(pinned).to_dict().items() if k != "phase_duration_s"
    }
    assert rest["cine_history"] == {**original["cine_history"], "lines_per_segment": 10}
    assert rest["rhythm"] == {**original["rhythm"], "fixed_until_s": 0.4122}
    assert {k: v for k, v in rest.items() if k not in ("cine_history", "rhythm")} == {
        k: v for k, v in original.items() if k not in ("cine_history", "rhythm")
    }
    # the pinned duration keeps its 14 lines; a protocol without a declaration has no such key
    same = _clinical_timing()
    _declare_phase_duration(same, 0.0399, "a4c")
    assert same["cine_history"]["lines_per_segment"] == default_lines
    assert "declared_timing" not in MRProtocol.from_dict(pinned).to_dict()
    # a declaration that disagrees with the protocol is refused
    wrong = {
        **declared,
        "declared_timing": {**declared["declared_timing"], "lines_per_segment": 14},
    }
    with pytest.raises(ValueError, match="declared_timing must name"):
        MRProtocol.from_dict(wrong)


def test_the_source_period_note_states_the_recorded_window_of_the_cine():
    from types import SimpleNamespace

    from cardioforger.imaging.mr.cine_history_source import _source_period_note

    note = _source_period_note
    first = SimpleNamespace(start_time_s=0.004, phases=20, phase_duration_s=0.0399)
    third = SimpleNamespace(start_time_s=1.602, phases=20, phase_duration_s=0.0399)
    fast = SimpleNamespace(start_time_s=0.602, phases=20, phase_duration_s=0.0299)
    # the first beat of 0.8 s keeps the text of every earlier scanner metadata
    assert note(first) == "Recorded .004-.802 s window repeated; seam is not multibeat physiology"
    assert note(third).startswith("Recorded 1.602-2.400 s window repeated")
    assert note(fast).startswith("Recorded .602-1.200 s window repeated")
