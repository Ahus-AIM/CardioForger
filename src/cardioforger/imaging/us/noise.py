"""Electronic (thermal) receive noise of the ultrasound engine, ``receive.noise_db``.

Each transmit's channel data gets complex white Gaussian noise in the received band (shaped by
the receive pulse spectrum, ``USEngine.receive_noise``) before beamforming, so the noise passes
the same beamformer, compounding and depth gain as the echoes: its texture is the band-limited,
beamformed grain of a real noise floor and the depth gain (TGC) lifts it with depth, while the
echoes are attenuated. The level is fixed, not normalized per frame: ``noise_db`` is the mean
noise intensity at the 5 cm reference depth relative to the mean speckle intensity there of a
uniform medium with ``diffuse_rms_relative`` 1 (the myocardium), both before the depth gain.
The tissue level comes from the phantom of the depth-gain calibration (``depth_gain.py``), the
noise level from beamforming noise-only frames with the same smoothing and lines; both are
computed once per protocol identity and device with fixed seeds, and the depth-gain
calibration itself contains no noise. Every B-mode frame draws its noise from its own
generator, seeded by the render seed and the frame number, so a frame's noise does not depend
on how many frames were rendered before it.

``receive.noise_floor_db`` replaces that channel noise in B-mode formation by a complex
Gaussian term on the polar IQ grid (``polar``), added before the depth gain/TGC and log
compression. Electronic noise passes only the receive beamformer, not the two-way PSF: axially
it carries the receive band; laterally each depth row is filtered along the lines by the
one-way receive response, whose angular spectrum is the engine's receive window over the active
aperture at that depth (``beamform.half_aperture``) at ``x = lambda nu`` (``nu`` cycles per
radian; center line, ``sin theta ~ theta``), exact for a continuous-wave receive aperture.
Each row has unit variance, scaled to ``noise_floor_db`` re the same phantom tissue intensity
at 5 cm; that level absorbs the incoherent sum over transmits. The term is drawn afresh per
frame (independent between frames); the chest-wall haze and lung tail (``lung_clutter``) are
quasi-static, fixed kernels seeded by the frame's own echoes.

``receive.noise_floor_post_gain_db`` adds a second, independent draw of the same term for the
noise that enters after the analogue TGC amplifier (ADC quantization, digital stages): fixed
relative to full scale, so flat on the display instead of rising with depth
(``polar_post_gain_sigma``: 1 / gain(r) on the pre-gain grid). It is the grain of the near
field, where the depth gain leaves the thermal term 16 dB (2 cm) to 28 dB (1 cm) under its
5 cm level; deep, the two add in power and the thermal term dominates.
"""

import math

import torch

from cardioforger.imaging.us import apodization, beamform, depth_gain
from cardioforger.imaging.us.lung_clutter import carrier, radial_grid
from cardioforger.imaging.us.transmit import REFERENCE_DISTANCE_M

CALIBRATION_SEED = 20261024
CALIBRATION_FRAMES = 16
FRAME_STREAM = 9  # seed stream of the per-frame noise generators (scatterers use 0-8)

_CACHE = {}  # (protocol identity, device) -> (unit-noise intensity, tissue intensity)


def calibration(engine):
    """``(noise, tissue)``: mean intensity at 5 cm of unit channel noise after beamforming and
    compounding, and of the reference tissue (``depth_gain.tissue_reference_intensity``)."""
    key = depth_gain.calibration_key(engine)
    if key not in _CACHE:
        p = engine.protocol
        generator = torch.Generator(device=engine.device).manual_seed(CALIBRATION_SEED)
        lines = slice(p.lines // 4, p.lines - p.lines // 4)
        intensity = torch.zeros(p.samples_axial, dtype=torch.float64, device=engine.device)
        for _ in range(CALIBRATION_FRAMES):
            polar = 0
            for tx in range(engine.scheme.count):
                polar = polar + engine.beamform(tx, engine.receive_noise(generator))
            envelope = engine.envelope(polar, tgc=False)
            intensity += envelope[:, lines].double().square().mean(1) / CALIBRATION_FRAMES
        smooth = depth_gain.smoothed_profile(intensity, p)
        noise = float(smooth[depth_gain.reference_row(p, engine.device)])
        _CACHE[key] = (noise, depth_gain.tissue_reference_intensity(engine))
    return _CACHE[key]


def channel_sigma(engine, noise_db):
    """Scale of ``engine.receive_noise`` that puts the noise ``noise_db`` relative to the
    reference tissue at 5 cm."""
    noise, tissue = calibration(engine)
    return 10 ** (noise_db / 20) * (tissue / noise) ** 0.5


def frame_generator(seed, frame, device):
    """Generator of B-mode frame ``frame`` (index from the protocol start)."""
    generator = torch.Generator(device=device)
    generator.manual_seed((int(seed) * 1000 + FRAME_STREAM) * 1_000_000 + int(frame))
    return generator


def describe(engine, noise_db):
    noise, tissue = calibration(engine)
    return {
        "enabled": True,
        "noise_db": noise_db,
        "reference": "mean intensity at 5 cm (before depth gain) of a uniform medium with "
        "diffuse_rms_relative 1, from the depth-gain phantom of this protocol",
        "model": "complex white Gaussian channel noise in the received band (shaped by the "
        "receive pulse spectrum) added per transmit before beamforming; passes beamforming, "
        "compounding, depth gain and TGC like the echoes; seeded per B-mode frame",
        "channel_sigma": channel_sigma(engine, noise_db),
        "unit_noise_intensity_at_5cm": noise,
        "tissue_intensity_at_5cm": tissue,
        "calibration_seed": CALIBRATION_SEED,
        "calibration_frames": CALIBRATION_FRAMES,
        "depth_gain_calibration_includes_noise": False,
    }


def polar_sigma(engine, noise_floor_db):
    """Amplitude of ``polar`` whose intensity is ``noise_floor_db`` re the reference tissue at
    5 cm before depth gain (``depth_gain.tissue_reference_intensity``)."""
    return 10 ** (noise_floor_db / 20) * depth_gain.tissue_reference_intensity(engine) ** 0.5


def polar_post_gain_sigma(engine, noise_floor_post_gain_db):
    """(samples_axial, 1) amplitude of the post-gain (ADC / digital-stage) noise floor,
    ``noise_floor_post_gain_db`` re the reference tissue at 5 cm: it enters after the TGC
    amplifier, so it is flat on the display and falls as 1 / gain(r) on the pre-gain IQ grid.
    Both floors share the 5 cm reference, so equal values mean equal displayed floors there."""
    gain = engine.display_gain()[:, :1]
    row = int((engine.polar_depth[:, 0] - REFERENCE_DISTANCE_M).abs().argmin())
    return polar_sigma(engine, noise_floor_post_gain_db) * gain[row] / gain


def receive_transfer(p, device, n, *, f_number=None):
    """(samples_axial, n) lateral transfer over ``n`` line frequencies: the receive window at
    ``x = lambda nu`` over each row's active aperture, unit mean power per row."""
    radius = radial_grid(p, device)
    half = beamform.half_aperture(p, radius, torch.ones_like(radius), f_number=f_number)
    pitch = math.radians(p.sector_angle_deg) / (p.lines - 1)
    x = p.speed_of_sound_m_s / p.receive_frequency_hz * torch.fft.fftfreq(n, pitch, device=device)
    w = apodization.window(p.receive_apodization, x.abs() / half[:, None], p.receive_tukey_alpha)
    return w / w.square().mean(1, keepdim=True).sqrt().clamp_min(1e-12)


def polar(engine, generator, sigma):
    """Receiver noise (samples_axial, lines) complex64 on the polar IQ grid, variance sigma^2
    (``sigma`` a scalar, or a (samples_axial, 1) column for a depth-dependent level)."""
    p = engine.protocol
    n = 2 * p.lines  # drawn on twice the lines, cropped: no wrap-around across the sector
    shape = (p.samples_axial, n)
    white = torch.randn(shape, dtype=torch.complex64, device=engine.device, generator=generator)
    # Axial receive band at baseband: a range frequency nu maps to f_rx + nu c / 2.
    spacing = (p.depth_m - p.near_m) / (p.samples_axial - 1)
    offset = torch.fft.fftfreq(p.samples_axial, spacing, device=engine.device)
    offset = offset * p.speed_of_sound_m_s / 2
    width = p.receive_frequency_hz * p.receive_fractional_bandwidth
    width /= 2 * math.sqrt(2 * math.log(2))
    if hasattr(engine, "tensor_fractional_bandwidth"):
        width = engine.sigma
    band = torch.exp(-0.5 * (offset / width).square())
    band = band / band.square().mean().sqrt()  # unit variance per sample
    spectrum = torch.fft.ifft(torch.fft.fft2(white) * band[:, None], dim=0)
    transfer = receive_transfer(
        p, engine.device, n, f_number=getattr(engine, "tensor_receive_f_number", None)
    )
    shaped = torch.fft.ifft(spectrum * transfer, dim=1)[:, : p.lines]
    return sigma * shaped * carrier(p, engine.device)


def polar_floors(engine, seed, frame):
    """The canonical independent pre- and post-gain draws in scanner order."""
    p = engine.protocol
    if p.noise_floor_db is None and p.noise_floor_post_gain_db is None:
        return None, None
    generator = frame_generator(seed, frame, engine.device)
    pre = (
        None
        if p.noise_floor_db is None
        else polar(engine, generator, polar_sigma(engine, p.noise_floor_db))
    )
    post = (
        None
        if p.noise_floor_post_gain_db is None
        else polar(engine, generator, polar_post_gain_sigma(engine, p.noise_floor_post_gain_db))
    )
    return pre, post


def describe_polar(engine, noise_floor_db, noise_floor_post_gain_db=None):
    sigma = polar_sigma(engine, noise_floor_db)
    return {
        "enabled": True,
        "domain": "polar IQ before depth gain/TGC and log compression",
        "noise_floor_db": noise_floor_db,
        "noise_floor_post_gain_db": noise_floor_post_gain_db,
        "post_gain_model": (
            None
            if noise_floor_post_gain_db is None
            else "independent draw of the same term at sigma / gain(r), i.e. flat on the "
            "display (noise entering after the TGC amplifier), same 5 cm reference"
        ),
        "reference": "mean intensity at 5 cm (before depth gain) of a uniform medium with "
        "diffuse_rms_relative 1, from the depth-gain phantom of this protocol",
        "model": "complex Gaussian on the polar grid, axially shaped by the receive band, "
        "laterally by the one-way receive aperture response (receive window over the active "
        "aperture per depth); fresh per B-mode frame; replaces channel noise",
        "sigma": sigma,
        "tissue_intensity_at_5cm": depth_gain.tissue_reference_intensity(engine),
        "exposure_reference": engine.protocol.exposure_reference,
        "sigma_over_exposure_reference": (
            None
            if engine.protocol.exposure_reference is None
            else sigma / engine.protocol.exposure_reference
        ),
    }
