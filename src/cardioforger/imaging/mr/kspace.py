"""Cartesian 2D k-space formation for one cine stack, independent of the signal model.

Linear phase-encode order: line i (0..ny-1) of a phase is acquired at
``phase_start + i * phase_duration / ny`` and samples centered k-space row ``i - ny//2``
(the unshifted FFT row ``(i - ny//2) % ny``), so the k-space center is acquired mid-window.
Each line comes from the FFT of the slab image of the saved frame nearest its acquisition
time. All transforms are orthonormal, so white noise of standard deviation sigma per
real/imaginary component has the same sigma per image pixel. Other orderings (centric,
interleaved) are future work: change ``line_rows`` only.
"""

import numpy as np
import torch

from cardioforger.imaging.ct import gating


def line_rows(ny):
    """Unshifted FFT row index acquired by line i, shape (ny,)."""
    return (np.arange(ny) - ny // 2) % ny


def line_times(protocol):
    """Acquisition time of every line, shape (phases, ny)."""
    if getattr(protocol, "pulse_sequence", None) is not None:
        from .pulse_acquisition import source_line_times

        return source_line_times(protocol)
    if getattr(protocol, "cine_history", None) is not None:
        from .cine_schedule import build_segmented_cine_schedule

        spec = protocol.cine_history
        schedule = build_segmented_cine_schedule(
            matrix_phase=protocol.matrix[0],
            phases=protocol.phases,
            lines_per_segment=spec.lines_per_segment,
            tr_s=protocol.tr_ms * 0.001,
            te_s=protocol.te_ms * 0.001,
            cycle_duration_s=protocol.phases * protocol.phase_duration_s,
            startup_cycles=spec.startup_cycles,
            source_start_s=protocol.start_time_s,
        )
        return schedule.line_table()[1]
    starts = protocol.start_time_s + protocol.phase_duration_s * np.arange(protocol.phases)
    return starts[:, None] + protocol.line_times_offset_s[None, :]


def map_lines_to_frames(protocol, frame_times_s, max_gap_s=None):
    """Nearest saved frame per line, shape (phases, ny); frames are never interpolated."""
    gap = gating.default_max_gap(frame_times_s) if max_gap_s is None else max_gap_s
    return gating.nearest_frames(line_times(protocol).ravel(), frame_times_s, gap).reshape(
        protocol.phases, protocol.matrix[0]
    ), gap


def assemble(frame_images, frame_index, protocol):
    """k-space (phases, ny, nx) from per-frame slab images and the line -> frame table.

    ``frame_images`` is (F, ny, nx) real; ``frame_index`` (phases, ny) indexes its first axis.
    """
    ny = protocol.matrix[0]
    spectra = torch.fft.fft2(frame_images.to(torch.complex64), norm="ortho")
    by_row = np.empty_like(np.asarray(frame_index))
    by_row[:, line_rows(ny)] = frame_index  # FFT row r is acquired by line i with rows[i] == r
    rows = torch.arange(ny, device=spectra.device)
    return spectra[torch.as_tensor(by_row, device=spectra.device), rows[None, :], :]


def add_noise(kspace, sigma, seed):
    """Complex Gaussian noise, sigma per real and imaginary component (reproducible)."""
    if sigma == 0:
        return kspace
    generator = torch.Generator(device=kspace.device).manual_seed(int(seed))
    real = torch.randn(kspace.shape, generator=generator, device=kspace.device)
    imag = torch.randn(kspace.shape, generator=generator, device=kspace.device)
    return kspace + sigma * torch.complex(real, imag)


def reconstruct(kspace):
    """Magnitude images (phases, ny, nx)."""
    return torch.fft.ifft2(kspace, norm="ortho").abs()


def reconstruct_zero_filled(spectra, factor=1):
    """Inverse FFT over the last two axes of acquired ``spectra`` on a grid ``factor`` times finer.

    ``factor`` 1 is exactly ``torch.fft.ifft2(spectra, norm="ortho")``. Otherwise the spectra
    (FFT order, k = 0 at index 0) are centered, zero-padded symmetrically to ``factor`` times the
    samples per axis (the k = 0 sample stays at the center), transformed back and multiplied by
    ``factor`` so that intensities are unchanged (orthonormal scaling divides by the sample
    count's root): the result is the sinc interpolation of the plain image, equal to it at every
    ``factor``-th pixel, with the same mean. Even sample counts keep their single Nyquist row and
    column on the negative side, as the plain reconstruction does. No filter is applied."""
    if factor == 1:
        return torch.fft.ifft2(spectra, norm="ortho")
    ny, nx = spectra.shape[-2:]
    my, mx = ny * factor, nx * factor
    padded = spectra.new_zeros(*spectra.shape[:-2], my, mx)
    oy, ox = (my - ny) // 2, (mx - nx) // 2
    padded[..., oy : oy + ny, ox : ox + nx] = torch.fft.fftshift(spectra, dim=(-2, -1))
    image = torch.fft.ifft2(torch.fft.ifftshift(padded, dim=(-2, -1)), norm="ortho")
    return image * factor


def combined_zero_filled(kspace, factor=1):
    """Coil-combined magnitude (phases, ny*factor, nx*factor) of stored multicoil ``kspace``.

    ``kspace`` is the (channels, phases, ny, nx) complex array the scanner saves as ``kspace.npz``.
    The channels are combined exactly as the cine acquisition combines them (root of the sum of
    squares, ``tensor_acquisition.combine_rss``; a single channel is its magnitude) after
    :func:`reconstruct_zero_filled`, so ``factor`` 1 is the stored ``magnitude`` (to float rounding)
    and every ``factor``-th pixel of a finer grid equals it. A display reconstruction: the acquired
    data and the stored magnitude are not changed."""
    from .tensor_acquisition import combine_rss

    images = reconstruct_zero_filled(torch.as_tensor(kspace)[None], factor)
    if images.shape[1] == 1:
        return images[0, 0].abs()
    return combine_rss(images)[0]
