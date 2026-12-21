"""Depth gain of the ultrasound display, calibrated on a uniform speckle phantom.

``protocol.depth_gain = "phantom"`` replaces the geometric ``(r / 5 cm)^2`` spreading law with
the gain a scanner's time-gain compensation would be set to on a uniform phantom: the engine
images a box of uniformly random scatterers (the protocol's own array, transmits, elevation
profile, beamformer and medium attenuation) and the depth gain is the inverse square root of
the smoothed mean speckle intensity over the central half of the lines, equal to 1 at
``REFERENCE_DISTANCE_M``. A uniform medium of the declared attenuation then has a flat mean
brightness over depth, whatever the beam geometry; any later change of the transmit, receive or
elevation model is calibrated by the same procedure without a new law. ``tgc_db_per_cm`` adds a
user slope on top (0 for the calibrated flat response). Depth only: the brightness change
towards the sector edges (steering losses) is kept.
"""

import math
from dataclasses import replace

import torch
import torch.nn.functional as F

from cardioforger.imaging.us.lung_clutter import SCENE_RECEIVE_KEYS
from cardioforger.imaging.us.protocol import DEFAULTS
from cardioforger.imaging.us.transmit import REFERENCE_DISTANCE_M

PHANTOM_DENSITY_PER_MM3 = 0.25  # mean intensity only (incoherent sum): speckle need not develop
PHANTOM_REALISATIONS = 2
PHANTOM_SEED = 20261023
SMOOTHING_M = 0.005  # moving-average window of the intensity profile
MAX_GAIN_DB = 40.0  # cap relative to the reference depth (the near field has little signal)
ELEVATION_WIDTHS = 2.5  # slab half-thickness in 1/e one-way beam widths (two-way exp(-2 y^2/w^2))
UNIFORM_ELEVATION_HALF_M = 0.01  # slab half-thickness without an elevation lens


_CACHE = {}  # (protocol identity, device) -> (gain, description, reference); deterministic

# Neither the uniform volume phantom nor the channel-noise calibration has
# anatomical surfaces, chest scatterers, or a final display pass.
_POST_CALIBRATION_DEFAULTS = {
    **{key: DEFAULTS[key] for key in SCENE_RECEIVE_KEYS},
    "gain_db": 0.0,
    "dynamic_range_db": 60.0,
    "tgc_db_per_cm": 0.0,
    "coupling_strength": 0.0,
    "chest_muscle_texture": 0.0,
}


def calibration_key(engine):
    """Phantom/noise identity; material flags do not act on ungrouped volume sources.

    Keep acquisition, propagation and receiver inputs that affect calibration.
    The public protocol identity still records the full scanner configuration.
    """
    protocol = engine.protocol
    # A uniform probe-local phantom has no world pose or display exposure.
    # Share one calibration across views of the same acquisition.
    if protocol.probe is not None or protocol.exposure_reference is not None:
        protocol = replace(protocol, probe=None, exposure_reference=None)
    if getattr(protocol, "scene_material_ownership", "legacy") != "legacy":
        protocol = replace(protocol, scene_material_ownership="legacy")
    if protocol.myocardial_backscatter_power:
        protocol = replace(protocol, myocardial_backscatter_power=0.0)
    if any(getattr(protocol, key) != value for key, value in _POST_CALIBRATION_DEFAULTS.items()):
        protocol = replace(protocol, **_POST_CALIBRATION_DEFAULTS)
    if protocol.realism.pressure_boundary or protocol.realism.pericardial_outer_layer:
        protocol = replace(
            protocol,
            realism=replace(protocol.realism, pressure_boundary=0.0, pericardial_outer_layer=0.0),
        )
    key = protocol.identity(), str(engine.device)
    if getattr(engine, "record_expansion", 1) != 1:
        key += (engine.samples, engine.classes, engine.max_path_m)
    return key


def _cached(engine):
    key = calibration_key(engine)
    if key not in _CACHE:
        from .calibration_cache import load_or_build

        _CACHE[key] = load_or_build(engine, key, _calibrate)
    return _CACHE[key]


def phantom_depth_gain(engine):
    """``(gain (samples_axial,) float32, description)`` for ``engine`` (see module docstring),
    computed once per protocol identity and device in a process."""
    return _cached(engine)[:2]


def tissue_reference_intensity(engine):
    """Mean envelope intensity (no depth gain) at ``REFERENCE_DISTANCE_M`` of a uniform medium
    whose scatterers have ``diffuse_rms_relative`` 1 (the myocardium), from the same phantom:
    the incoherent mean intensity is proportional to the summed squared amplitude per volume,
    ``density x E[a^2]``, which is ``PHANTOM_DENSITY_PER_MM3`` for the phantom's N(0, 1)
    amplitudes and 1 for the tissue law ``rms N(0, 1) / sqrt(density)`` (the calibration sums
    the intensity of its realisations)."""
    return _cached(engine)[2] / (PHANTOM_DENSITY_PER_MM3 * PHANTOM_REALISATIONS)


def smoothed_profile(intensity, protocol):
    """Moving average over ``SMOOTHING_M`` of an axial intensity profile (samples_axial,)."""
    p = protocol
    step = (p.depth_m - p.near_m) / (p.samples_axial - 1)
    window = max(1, round(SMOOTHING_M / step)) | 1  # odd
    padded = F.pad(intensity[None, None], (window // 2, window // 2), mode="replicate")
    return F.avg_pool1d(padded, window, stride=1)[0, 0]


def reference_row(protocol, device):
    """Index of the polar sample row nearest ``REFERENCE_DISTANCE_M``."""
    p = protocol
    depth = torch.linspace(p.near_m, p.depth_m, p.samples_axial, device=device)
    return int((depth - REFERENCE_DISTANCE_M).abs().argmin())


def _calibrate(engine):
    p, device = engine.protocol, engine.device
    half = math.radians(p.sector_angle_deg) / 2
    x_half = p.depth_m * math.sin(min(half, math.pi / 2)) + 0.005
    z_max = p.depth_m + 0.005
    widths = engine.elevation.width(torch.tensor([0.0, p.depth_m], dtype=torch.float32))
    widest = float(widths.max())
    y_half = UNIFORM_ELEVATION_HALF_M if math.isinf(widest) else ELEVATION_WIDTHS * widest
    box = torch.tensor([2 * x_half, 2 * y_half, z_max], device=device)
    corner = torch.tensor([-x_half, -y_half, 0.0], device=device)
    count = round(PHANTOM_DENSITY_PER_MM3 * float(box.prod()) * 1e9)
    generator = torch.Generator(device=device).manual_seed(PHANTOM_SEED)
    lines = slice(p.lines // 4, p.lines - p.lines // 4)
    intensity = torch.zeros(p.samples_axial, dtype=torch.float64, device=device)
    for _ in range(PHANTOM_REALISATIONS):
        positions = torch.rand(count, 3, device=device, generator=generator) * box + corner
        amplitude = torch.randn(count, device=device, generator=generator)
        envelope = engine.envelope(engine.image(positions, amplitude), tgc=False)
        intensity += envelope[:, lines].double().square().mean(1)
    smooth = smoothed_profile(intensity, p).clamp_min(1e-300)
    reference = smooth[reference_row(p, device)]
    gain = (reference / smooth).sqrt().clamp(max=10 ** (MAX_GAIN_DB / 20)).float()
    description = {
        "model": "phantom: depth gain = sqrt(I(5 cm) / I(r)), I the smoothed mean speckle "
        "intensity of a uniform scatterer box imaged by this engine over the central half of "
        "the lines; then tgc_db_per_cm on top",
        "phantom_box_m": [2 * x_half, 2 * y_half, z_max],
        "phantom_scatterers": count,
        "phantom_density_per_mm3": PHANTOM_DENSITY_PER_MM3,
        "realisations": PHANTOM_REALISATIONS,
        "seed": PHANTOM_SEED,
        "smoothing_m": SMOOTHING_M,
        "max_gain_db": MAX_GAIN_DB,
        "gain_db_range": [
            float(20 * torch.log10(gain.min())),
            float(20 * torch.log10(gain.max())),
        ],
    }
    return gain, description, float(reference)
