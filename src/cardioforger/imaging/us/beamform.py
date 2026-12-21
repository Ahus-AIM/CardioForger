"""Receive beamformers on the polar grid (probe coordinates) and their registry.

``delay_and_sum`` (default): per transmit, per element and pixel, the baseband sample at
the round-trip time (``transmit path + receive distance`` over the speed of sound, linear
interpolation) is rotated back to the carrier phase and summed coherently with a receive
aperture weight. The aperture is a declared window (``rectangular``, ``hanning``,
``tukey``) over a dynamic half-aperture ``min(r / (2 f_number), half array * cos)`` that
grows with depth until the array is used completely (``dynamic_aperture = false`` keeps the
full array); weights are normalized to sum 1 over the valid elements of each pixel.
Coherent compounding across transmits uses the declared ``compounding_weights`` (one per
transmit, default 1) times the scheme's own per-pixel weight (line interpolation of the
focused scheme); transmits that do not reach a pixel are skipped in the plan, so a focused
frame costs about one transmit worth of plan memory, not one per beam.

Adaptive beamformers (minimum variance, coherence factor) are registry seams that raise
``NotImplementedError``; they would replace ``DelayAndSum`` through the same factory
signature ``factory(protocol, element_x, scheme, pixels, samples)``.
"""

import math

import torch

from cardioforger.imaging.us import apodization
from cardioforger.imaging.us.transmit import arrival_path

MIN_ACTIVE_WEIGHT = 1e-6


def half_aperture(p, radius, along, *, f_number=None):
    """Half width (m, projected on the lateral axis) of the receive aperture."""
    half_array = p.elements * p.pitch_m / 2
    if not p.receive_dynamic_aperture:
        return (half_array * along).clamp_min(p.pitch_m)
    f_number = p.receive_f_number if f_number is None else f_number
    return torch.minimum(radius / (2 * f_number), half_array * along).clamp_min(p.pitch_m)


class DelayAndSum:
    """Receive delay-and-sum with declared apodisation and dynamic aperture."""

    def __init__(
        self,
        protocol,
        element_x,
        scheme,
        pixels,
        samples,
        pixel_chunk=8192,
        *,
        live_geometry=False,
        receive_f_number=None,
    ):
        device = element_x.device
        fs, c, f0 = (
            protocol.sampling_rate_hz,
            protocol.speed_of_sound_m_s,
            protocol.receive_frequency_hz,  # the received band (2 f0 for tissue harmonic)
        )
        elements = torch.zeros(len(element_x), 3, device=device)
        elements[:, 0] = element_x
        self.samples = samples
        self.pixel_count = len(pixels)
        self.element_x = element_x
        self.protocol = protocol
        self.receive_f_number = receive_f_number
        basis = (scheme, pixels, elements, pixel_chunk, fs, c, f0)
        self._live_basis = basis if live_geometry else None
        self.plan = (
            None
            if live_geometry
            else [self._transmit_plan(tx, *basis) for tx in range(scheme.count)]
        )

    def _transmit_plan(self, tx, scheme, pixels, elements, pixel_chunk, fs, c, f0):
        """Build the pixel indices, interpolation fractions and weights for one pulse."""
        weights = self.protocol.compounding_weights
        tx_weight = scheme.compounding_weight(tx, pixels)
        active = None
        if tx_weight is not None:
            keep = tx_weight.abs() > MIN_ACTIVE_WEIGHT
            active = None if bool(keep.all()) else keep.nonzero().flatten()
        chunks = []
        count = self.pixel_count if active is None else len(active)
        for start in range(0, count, pixel_chunk):
            if active is None:
                ids, p = None, pixels[start : start + pixel_chunk]
                local = None if tx_weight is None else tx_weight[start : start + pixel_chunk]
            else:
                ids = active[start : start + pixel_chunk]
                p, local = pixels[ids], tx_weight[ids]
            receive = torch.cdist(elements, p)  # (E, P)
            aperture = self.aperture(p)
            path = arrival_path(scheme, tx, p)
            travel = (receive + path[None]) / c
            sample = travel * fs
            i = sample.floor().long()
            valid = (i >= 0) & (i + 1 < self.samples)
            w = aperture * valid
            w = w / w.sum(0, keepdim=True).clamp_min(1e-12)
            if local is not None:
                w = w * local[None]
            if weights is not None:
                w = w * weights[tx]
            rotation = torch.polar(torch.ones_like(travel), 2 * math.pi * f0 * travel)
            chunks.append((ids, i.clamp(0, self.samples - 2), sample - i, rotation * w))
        return chunks

    def aperture(self, p):
        """Window weights (E, P) of the receive aperture for pixels ``p`` (P, 3)."""
        radius = p.square().sum(-1).sqrt()
        along = p[:, 2] / radius
        relative = self.element_x[:, None].abs() * along[None]
        normalized = (
            relative
            / half_aperture(self.protocol, radius, along, f_number=self.receive_f_number)[None]
        )
        return apodization.window(
            self.protocol.receive_apodization, normalized, self.protocol.receive_tukey_alpha
        )

    def __call__(self, tx, iq):
        """``iq`` (E, samples) complex baseband -> (pixels,) complex."""
        rows = torch.arange(iq.shape[0], device=iq.device)[:, None]
        out = []
        plan = (
            self.plan[tx]
            if self._live_basis is None
            else self._transmit_plan(tx, *self._live_basis)
        )
        for ids, i, f, w in plan:
            sampled = iq[rows, i] * (1 - f) + iq[rows, i + 1] * f
            out.append(((sampled * w).sum(0), ids))
        if all(ids is None for _, ids in out):
            return torch.cat([values for values, _ in out])
        image = torch.zeros(self.pixel_count, dtype=iq.dtype, device=iq.device)
        for values, ids in out:
            image[ids] = values
        return image


def _not_implemented(name):
    def factory(protocol, element_x, scheme, pixels, samples):
        raise NotImplementedError(
            f"Receive beamformer {name!r} is not implemented (registry seam; see beamform.py)"
        )

    factory.__name__ = name
    return factory


BEAMFORMERS = {
    "delay_and_sum": DelayAndSum,
    "minimum_variance": _not_implemented("minimum_variance"),
    "coherence_factor": _not_implemented("coherence_factor"),
}


def create_beamformer(
    protocol, element_x, scheme, pixels, samples, *, live_geometry=False, receive_f_number=None
):
    try:
        factory = BEAMFORMERS[protocol.beamformer]
    except KeyError:
        raise ValueError(
            f"Unknown receive beamformer {protocol.beamformer!r}; registry: {tuple(BEAMFORMERS)}"
        ) from None
    options = {"live_geometry": True} if live_geometry else {}
    if receive_f_number is not None:
        options["receive_f_number"] = receive_f_number
    return factory(protocol, element_x, scheme, pixels, samples, **options)


def describe(protocol):
    return {
        "beamformer": protocol.beamformer,
        "receive_apodization": protocol.receive_apodization,
        "receive_tukey_alpha": protocol.receive_tukey_alpha,
        "receive_f_number": protocol.receive_f_number,
        "dynamic_aperture": protocol.receive_dynamic_aperture,
        "compounding_weights": None
        if protocol.compounding_weights is None
        else list(protocol.compounding_weights),
    }
