"""Optional bounded propagation priors, in seconds and metres, before beamforming.

A frozen 1D near-field delay screen is sampled at each straight ray's crossing.
Transmit uses the aperture-center chief ray; receive uses every element's ray.
This eikonal approximation changes arrival phase, not transmit aperture diffraction,
refraction, amplitude focusing or attenuation. It is not full-wave propagation.
The screen is fixed in probe coordinates across transmits/frames. Fourier frequencies
sample a Gaussian covariance exp(-dx**2/(2*correlation_m**2)); 16 modes approximate
that ensemble covariance. A smooth 3-sigma bound reduces the nominal RMS slightly.

The channel kernel is h[0]=1, h[n*d]=strength*(1-decay)*decay**(n-1), n=1..echoes.
It acts on real deposited impulses before pulse filtering: zero input stays zero,
there is no acausal or circular tail, and ||h||_1 <= 1+strength. Thus output energy
is bounded by (1+strength)**2 times input energy. This is effective target-dependent
trailing clutter, not independent chest-wall multiple scattering. Harmonic-band
strength is explicit; default equal strength makes no suppression claim.
"""

import math
from dataclasses import dataclass

import torch

from cardioforger.imaging.materials import _finite


@dataclass(frozen=True)
class USAberration:
    delay_rms_s: float = 0.0
    correlation_m: float = 0.003
    screen_depth_m: float = 0.002
    seed: int = 0

    def __post_init__(self):
        _finite(self.delay_rms_s, "aberration.delay_rms_s", nonnegative=True)
        _finite(self.correlation_m, "aberration.correlation_m", positive=True)
        _finite(self.screen_depth_m, "aberration.screen_depth_m", positive=True)
        if self.delay_rms_s > 0.5e-6:
            raise ValueError("aberration.delay_rms_s must be <= 0.5 us (bounded weak screen)")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed < 2**63
        ):
            raise ValueError("aberration.seed must be an integer in [0, 2**63)")


@dataclass(frozen=True)
class USReverberation:
    strength: float = 0.0
    delay_s: float = 2e-6
    decay: float = 0.5
    echoes: int = 4
    harmonic_ratio: float = 1.0

    def __post_init__(self):
        for key in ("strength", "decay", "harmonic_ratio"):
            if not 0 <= _finite(getattr(self, key), f"reverberation.{key}") <= 1:
                raise ValueError(f"reverberation.{key} must lie in [0, 1]")
        _finite(self.delay_s, "reverberation.delay_s", positive=True)
        if (
            isinstance(self.echoes, bool)
            or not isinstance(self.echoes, int)
            or not 1 <= self.echoes <= 8
        ):
            raise ValueError("reverberation.echoes must be an integer in [1, 8]")


class DelayScreen:
    modes = 16

    def __init__(self, config, device):
        self.config = config
        # Draw on CPU to give the same screen identity on CPU and CUDA; evaluation stays
        # entirely on the target device, including the fused receive deposition.
        generator = torch.Generator().manual_seed(config.seed)
        normal = torch.randn(self.modes, generator=generator)
        self.standard_frequency = normal.to(device)
        self.frequency = (normal / config.correlation_m).to(device)
        self.phase = (2 * math.pi * torch.rand(self.modes, generator=generator)).to(device)
        self.scale = config.delay_rms_s * math.sqrt(2 / self.modes)
        self.screen_depth = config.screen_depth_m

    def at(self, x):
        if self.config.delay_rms_s == 0:
            return torch.zeros_like(x)
        value = torch.zeros_like(x)
        for w, phase in zip(self.frequency.unbind(), self.phase.unbind(), strict=True):
            value = value + torch.cos(w * x + phase)
        bound = 3 * self.config.delay_rms_s
        return bound * torch.tanh(value * self.scale / bound)

    def delay(self, points, element_x):
        """(N,E) one-way delays; targets before the infinitesimal screen get zero.

        The prescribed normal-incidence delay is angle independent. No grazing-ray
        slowness correction or elevation variation is inferred from this 1D prior.
        """
        z = points[:, 2:3]
        x = element_x[None] + (points[:, :1] - element_x[None]) * (
            self.screen_depth / z.clamp_min(1e-9)
        )
        return self.at(x) * (z > self.screen_depth)

    def describe(self):
        return {
            "model": "fixed probe-coordinate 1D near-field phase-delay screen",
            "delay_rms_s_nominal": self.config.delay_rms_s,
            "delay_bound_s_one_way": 3 * self.config.delay_rms_s,
            "correlation_m": self.config.correlation_m,
            "screen_depth_m": self.config.screen_depth_m,
            "seed": self.config.seed,
            "modes": self.modes,
            "arrival_arithmetic": "float64 receive geometry and travel-time sum; "
            "float32 screen, deposition and unchanged geometric attenuation",
            "transmit": "aperture-centre chief ray; no transmit aperture defocusing",
            "receive": "element-to-target straight-ray crossings of the same screen",
            "limits": "thin phase screen, angle-independent delay, no elevation variation, "
            "refraction, multiple scattering or calibration; bound reduces nominal RMS",
        }


def reverberate(impulses, config, sampling_rate_hz, harmonic=1, *, execution="auto"):
    """Finite causal echoes; ``execution='torch'`` retains the full oracle."""
    if execution not in ("auto", "torch"):
        raise ValueError("Echo execution must be auto or torch")
    strength = config.strength * (config.harmonic_ratio if harmonic > 1 else 1.0)
    if not isinstance(strength, torch.Tensor) and strength == 0:
        return impulses
    step = round(config.delay_s * sampling_rate_hz)
    if step < 1:
        raise ValueError("reverberation delay must span at least one channel sample")
    if execution == "auto":
        from .echo_train import finite_echo_train

        result = finite_echo_train(impulses, config, strength, step)
        if result is not None:
            return result
    out = impulses.clone()
    for echo in range(1, config.echoes + 1):
        offset = echo * step
        if offset >= impulses.shape[-1]:
            break
        gain = strength * (1 - config.decay) * config.decay ** (echo - 1)
        out[..., offset:] += gain * impulses[..., :-offset]
    return out
