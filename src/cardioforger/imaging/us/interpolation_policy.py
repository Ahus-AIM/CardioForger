"""Conservative eligibility for the experimental cubic formation interpolator.

The proof belongs to one freshly prepared engine, never the persistent geometry
cache. It certifies the actual scalar-generated responses and records their
versions; a nominal Gaussian protocol alone cannot certify arbitrary cp/H arrays.
"""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class _GeneratedGaussian:
    protocol: object
    pulse: torch.Tensor
    pulse_state: tuple
    transfer: torch.Tensor
    transfer_state: tuple


def _state(tensor):
    return tensor._version, tensor.requires_grad


def mark_scalar_gaussian(engine, controls):
    """Certify only the freshly regenerated, bounded scalar acoustic family.

    Explicit attenuation and rolloff regenerate class locations and class pulses;
    explicit power regenerates H. Missing controls and inference tensors retain
    KB6. All response arithmetic and scalar envelope comparisons use the response
    device. The normalized envelope is the one used by the isolated cubic proof.
    """
    engine.__dict__.pop("_formation_cubic_proof", None)
    names = ("myocardial_power", "attenuation_db_cm_mhz", "receiver_rolloff_hz")
    if controls is None or any(controls.get(name) is None for name in names):
        return
    pulse = getattr(engine, "class_pulse", None)
    transfer = getattr(engine, "myocardial_transfer", None)
    if pulse is None or transfer is None or pulse.is_inference() or transfer.is_inference():
        return
    p = engine.protocol
    rate = 2 * p.sampling_rate_hz
    sigma = (
        p.receive_frequency_hz * p.receive_fractional_bandwidth / (2 * math.sqrt(2 * math.log(2)))
    )
    if (
        engine.attenuation_model != "power_law"
        or p.receive_frequency_hz / rate > 0.0625
        or sigma / rate > 0.0625 * 0.65 / (2 * math.sqrt(2 * math.log(2)))
    ):
        return
    with torch.no_grad():
        power, alpha, rolloff = (
            torch.as_tensor(controls[name], device=pulse.device).detach() for name in names
        )
        lower_centre = p.receive_frequency_hz + engine.class_shift_hz.min()
        valid = (
            (power >= 0)
            & (power <= 4.5)
            & (alpha >= 0)
            & (rolloff >= 0)
            & (rolloff / rate <= 0.03)
            & (lower_centre / rate >= 0.0125)
        )
        if not bool(valid):
            return
    engine._formation_cubic_proof = _GeneratedGaussian(
        p, pulse, _state(pulse), transfer, _state(transfer)
    )


def select_interpolator(engine, requested):
    """Return the safe effective policy; identity/version changes select KB6."""
    if requested not in ("kb6", "auto"):
        raise ValueError("Formation interpolator must be kb6 or auto")
    if requested == "kb6":
        return "kb6"
    proof = getattr(engine, "_formation_cubic_proof", None)
    if (
        proof is None
        or engine.protocol is not proof.protocol
        or engine.class_pulse is not proof.pulse
        or getattr(engine, "myocardial_transfer", None) is not proof.transfer
        or proof.pulse.is_inference()
        or proof.transfer.is_inference()
        or _state(proof.pulse) != proof.pulse_state
        or _state(proof.transfer) != proof.transfer_state
    ):
        return "kb6"
    return "cubic4"


def cubic_correction(engine):
    """Exact Fourier transform of B3: sinc(nu)^4, retaining the KB6 guard."""
    frequency = torch.arange(engine.samples // 2 + 1, dtype=torch.float64, device=engine.device)
    frequency *= engine.protocol.sampling_rate_hz / engine.samples
    nu = frequency / (2 * engine.protocol.sampling_rate_hz)
    return frequency, (torch.exp(2j * math.pi * nu * 6) / torch.sinc(nu).pow(4)).to(torch.complex64)
