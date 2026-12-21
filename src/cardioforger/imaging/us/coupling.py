"""Probe-local coupling echo approximation, independent of fitted anatomy.

Gel0-1.5mm, epidermis1.5-2.0mm and dermis2-4.5mm. Independent
receiver clutter adds incoherent power after depth compensation, before log
compression. This is not a layered propagation or harmonic multipath solver.
The seeded field is fixed across frames to avoid sequence flicker.
"""

import torch
from torch.nn import functional as F

LAYERS = (
    (901, "gel", 0.0, 0.0015, (145, 215, 240)),
    (902, "epidermis", 0.0015, 0.002, (245, 170, 130)),
    (903, "dermis", 0.002, 0.0045, (200, 130, 150)),
)


def labels(axial_depth_m):
    """Separate US overlay IDs; never written into the anatomical volume."""
    result = torch.zeros_like(axial_depth_m, dtype=torch.int32)
    for code, _name, low, high, _color in LAYERS:
        result = torch.where((axial_depth_m >= low) & (axial_depth_m < high), code, result)
    return result


def power(radial_m, lines, sector_deg, *, seed=7, rings=True):
    """Fixed complex source field, radially correlated and smoothly depth faded."""
    radial = radial_m[:, 0] if radial_m.ndim == 2 else radial_m.flatten()
    angle = torch.linspace(
        -sector_deg / 2, sector_deg / 2, lines, device=radial.device, dtype=radial.dtype
    ).deg2rad()
    z = radial[:, None] * angle.cos()[None]
    generator = torch.Generator(device=radial.device).manual_seed(seed)
    noise = torch.randn(
        (2, 1, len(radial), lines), generator=generator, device=radial.device, dtype=radial.dtype
    )
    step = float((radial[-1] - radial[0]) / (len(radial) - 1))
    count = max(2, min(len(radial), round(0.004 / step)))
    kernel = torch.exp(
        -torch.arange(count, device=radial.device, dtype=radial.dtype) * step / 0.0008
    )
    kernel = kernel / kernel.square().sum().sqrt()
    noise = F.conv2d(F.pad(noise, (0, 0, count - 1, 0)), kernel.flip(0)[None, None, :, None])
    grain = noise.square().sum(0)[0] / 2
    # Broad lateral heterogeneity avoids a spatially uniform near-field band.
    patch = 0.65 + 0.35 * (7 * angle[None] + z / 0.002).sin().square()
    clutter = 0.025 * torch.exp(-z / 0.007) * patch * grain.sqrt()
    if not rings:
        return clutter.square()
    ring = sum(
        amplitude * torch.exp(-((z - boundary) / 0.00035).square())
        for boundary, amplitude in ((0.0015, 0.10), (0.002, 0.07), (0.0045, 0.05))
    )
    return (ring * (0.5 + 0.5 * grain.sqrt()) + clutter).square()


def apply(envelope, radial_m, sector_deg, reference, strength, *, seed=7, field=None):
    if not isinstance(strength, torch.Tensor) and strength == 0:
        return envelope
    if field is None:
        field = power(radial_m, envelope.shape[-1], sector_deg, seed=seed)
    combined = envelope.square() + (reference * strength) ** 2 * field
    if isinstance(strength, torch.Tensor):
        positive = combined > 0
        return torch.where(positive, torch.where(positive, combined, 1).sqrt(), 0)
    return combined.sqrt()
