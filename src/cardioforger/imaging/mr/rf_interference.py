"""Narrow-band RF interference added to the acquired readouts (zipper artifact).

External RF (a door leak, a faulty device, an unshielded lead) couples into the receive chain as
a tone at some frequency offset from the scanner's center frequency. It is added to the digitised
signal of every readout, so it is a term of the raw data, not of the image: the sample at
readout time ``m dt`` of a line acquired at scanner time ``t`` is

    a_c * exp(i [2 pi f (t + m dt) + theta_line + phi_c]),     dt = T_readout / nx,

in the receive channel c with its own coupling ``a_c exp(i phi_c)``. The readout transform maps
the offset to the pixel ``(nx - 1)/2 + f T_readout`` along the frequency-encode axis and the
line-to-line phase (the acquisition clock ``2 pi f t`` plus an independent jitter) to the
phase-encode direction. The bandwidth per pixel is 1/T_readout (2.5 kHz for the 0.4 ms readout
of the default cine); a tone outside +-BW/2 is removed by the receiver's anti-alias filter.
"""

import math

import numpy as np
import torch


def interference_rows(
    spec, echo_times_s, *, nx, readout_duration_s, channels, sigma, device, dtype=torch.complex64
):
    """Complex (C, A, nx) interference of A acquired readouts; ``sigma``: noise SD per component."""
    echo = torch.as_tensor(np.asarray(echo_times_s, float), dtype=torch.float64)
    lines = echo.shape[0]
    pixel = (nx - 1) / 2 + spec.frequency_hz * readout_duration_s
    half_band = nx / 2
    if abs(pixel - (nx - 1) / 2) > half_band:
        # beyond the receiver bandwidth: removed by the anti-alias filter
        return torch.zeros((channels, lines, nx), dtype=dtype, device=device)
    generator = torch.Generator().manual_seed(int(spec.seed))
    coupling = 0.5 + 0.5 * torch.rand(channels, generator=generator, dtype=torch.float64)
    channel_phase = 2 * math.pi * torch.rand(channels, generator=generator, dtype=torch.float64)
    jitter = spec.phase_jitter_rad * torch.randn(lines, generator=generator, dtype=torch.float64)
    m = ((torch.arange(nx) + nx // 2) % nx - nx // 2).to(torch.float64)  # time order of FFT index
    sample_phase = -2 * math.pi * m * pixel / nx
    line_phase = 2 * math.pi * spec.frequency_hz * echo + jitter  # (A,)
    phase = (
        sample_phase[None, None, :] + line_phase[None, :, None] + channel_phase[:, None, None]
    )  # (C, A, nx)
    amplitude = float(sigma) * spec.amplitude_sigma * coupling
    rows = amplitude[:, None, None] * torch.polar(torch.ones_like(phase), phase)
    return rows.to(device=device, dtype=dtype)
