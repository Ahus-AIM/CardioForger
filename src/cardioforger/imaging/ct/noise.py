"""Detector model on line integrals: Poisson photon noise, blur, electronic noise.

The seed is always supplied. With the default detector (no blur, no electronic noise)
``apply_detector`` is exactly ``add_poisson_noise`` (or the identity without noise).
"""

import math

import torch
import torch.nn.functional as F


def add_poisson_noise(line_integrals, photons_per_ray, seed):
    """Detected counts ~ Poisson(I0 exp(-p)); returns -log(max(counts, 1) / I0).

    Zero counts are clamped to one photon (a documented bias at photon starvation).
    Electronic noise, blur (``apply_detector``) and scatter are separate.
    """
    generator = torch.Generator(device=line_integrals.device)
    generator.manual_seed(int(seed))
    expected = photons_per_ray * torch.exp(-line_integrals.float())
    counts = torch.poisson(expected, generator=generator)
    return (-torch.log(counts.clamp(min=1.0) / photons_per_ray)).to(line_integrals.dtype)


def gaussian_blur_detector(counts, sigma_px):
    """Separable Gaussian PSF over the last two (rows, cols) axes, replicate-padded edges."""
    radius = max(1, math.ceil(3.0 * sigma_px))
    offsets = torch.arange(-radius, radius + 1, dtype=counts.dtype, device=counts.device)
    kernel = torch.exp(-0.5 * (offsets / sigma_px) ** 2)
    kernel = kernel / kernel.sum()
    shape = counts.shape
    image = counts.reshape(-1, 1, shape[-2], shape[-1])
    image = F.pad(image, (radius, radius, 0, 0), mode="replicate")
    image = F.conv2d(image, kernel.reshape(1, 1, 1, -1))
    image = F.pad(image, (0, 0, radius, radius), mode="replicate")
    image = F.conv2d(image, kernel.reshape(1, 1, -1, 1))
    return image.reshape(shape)


def apply_detector(line_integrals, acquisition, seed, *, expected_counts=None, air_reference=None):
    """Measured line integrals for ``acquisition.detector``.

    Counts ~ Poisson(I0 exp(-p)), blurred by the detector PSF, plus Gaussian electronic noise
    (sigma in counts, drawn from a generator seeded ``seed + 1`` so the Poisson draws are
    unchanged), then ``-log(max(counts, 1) / I0)``. Without noise the blur alone acts on the
    expected counts. Explicit noise-free expected counts retain fractional values
    (only a machine-tiny floor); sampled counts keep the one-count floor. Returns
    the input unchanged when nothing applies.
    """
    detector = acquisition.detector
    if detector.ideal and expected_counts is None:
        if not acquisition.noise:
            return line_integrals
        return add_poisson_noise(line_integrals, acquisition.photons_per_ray, seed)
    photons = acquisition.photons_per_ray
    expected = (
        photons * torch.exp(-line_integrals.float())
        if expected_counts is None
        else expected_counts.to(torch.float32 if acquisition.noise else line_integrals.dtype)
    )
    air = photons if air_reference is None else air_reference.to(expected.dtype)
    if acquisition.noise:
        generator = torch.Generator(device=line_integrals.device)
        generator.manual_seed(int(seed))
        counts = torch.poisson(expected, generator=generator)
    else:
        counts = expected
    if detector.blur_sigma_px > 0:
        counts = gaussian_blur_detector(counts, detector.blur_sigma_px)
        if air_reference is not None:
            air = gaussian_blur_detector(air, detector.blur_sigma_px)
    if detector.electronic_noise_counts > 0:
        generator = torch.Generator(device=line_integrals.device)
        generator.manual_seed(int(seed) + 1)
        counts = counts + detector.electronic_noise_counts * torch.randn(
            counts.shape, generator=generator, device=counts.device, dtype=counts.dtype
        )
    # A deterministic expectation may be a positive fraction of a photon. Only
    # sampled observations (and the unchanged older path) use the one-count floor.
    floor = 1.0 if acquisition.noise or expected_counts is None else torch.finfo(counts.dtype).tiny
    return (-torch.log(counts.clamp(min=floor) / air)).to(line_integrals.dtype)
