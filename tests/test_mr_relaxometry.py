"""History predictor and inversion checked against the full Bloch acquisition."""

from dataclasses import replace

import torch
from test_mr_pulse_sequences import bank_fixture

from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.mr.pulse_acquisition import acquire_pulse_sequence


def protocol(kind):
    # Explicit fixtures have no source placeholders; binding is unnecessary for
    # an independent uniform source and an existing program description.
    import json

    from cardioforger.imaging.mr.protocol import MRProtocol

    raw = json.loads(default_config_path(f"mr_{kind}_mapping.json").read_text())
    raw.pop("pulmonary")
    p = MRProtocol.from_dict(raw)
    return replace(
        p, matrix=(4, 4), views_per_segment=4, start_time_s=0.0, phase_duration_s=1.0, tr_ms=2000.0
    )


def native_signal(kind, t1=1030.0, t2=40.0, b1=1.0, frequency=0.0):
    bank, geometry = bank_fixture(t1=t1 / 1000, t2=t2 / 1000, frequency=frequency)
    bank = replace(
        bank, sources=replace(bank.sources, excitation_scale=bank.sources.excitation_scale * b1)
    )
    p = protocol(kind)
    result = acquire_pulse_sequence(
        bank,
        p,
        geometry=geometry,
        slab_coordinates=torch.zeros((1, 4, 4, 3), dtype=torch.float64),
        axes_world=torch.eye(3, dtype=torch.float64),
        global_excitation=torch.ones_like(bank.sources.pd[0]) * b1,
        checkpoint_history=False,
    )
    return result.arrays["variant_complex"][:, 0, 0, 0, None]


def test_receiver_sigma_survives_fft_and_unit_norm_coil_combination():
    from cardioforger.imaging.mr.tensor_acquisition import combine_roemer

    generator = torch.Generator().manual_seed(91)
    shape = (128, 8, 1, 16, 16)
    noise = (
        torch.complex(
            torch.randn(shape, generator=generator, dtype=torch.float64),
            torch.randn(shape, generator=generator, dtype=torch.float64),
        )
        * 0.0123
    )
    sensitivities = torch.complex(
        torch.randn((8, 16, 16), generator=generator, dtype=torch.float64),
        torch.randn((8, 16, 16), generator=generator, dtype=torch.float64),
    )
    image = combine_roemer(torch.fft.ifft2(noise, norm="ortho"), sensitivities)
    torch.testing.assert_close(
        image.real.std(), torch.tensor(0.0123, dtype=torch.float64), rtol=0.025, atol=0
    )
    torch.testing.assert_close(
        image.imag.std(), torch.tensor(0.0123, dtype=torch.float64), rtol=0.025, atol=0
    )
