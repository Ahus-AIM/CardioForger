"""Frozen phased-array ultrasound protocol (schema 1).

Scatterer/noise seeds are run arguments; the optional frozen delay screen has its
own explicit protocol seed. All propagation priors are optional.
``probe`` is either an explicit pose in mesh coordinates or ``None`` (derive the apical
four-chamber pose from the first frame, see ``probe.py``).
"""

import hashlib
import json
import math
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from cardioforger.imaging.materials import _finite, _keys, _text
from cardioforger.imaging.us.apodization import WINDOWS
from cardioforger.imaging.us.beamform import BEAMFORMERS
from cardioforger.imaging.us.elevation import PROFILES
from cardioforger.imaging.us.propagation import USAberration, USReverberation
from cardioforger.imaging.us.realism import USRealism
from cardioforger.imaging.us.transmit import SCHEMES

SCHEMA = 1
ATTENUATION_MODELS = ("centre_frequency", "power_law")
DEPTH_GAINS = ("geometric", "phantom")
FOCUS_MODELS = ("virtual_source", "gaussian_wavefront")
SPECTRUM_SUPPORTS = ("reference", "full")
MOTION_SAMPLING = ("nearest", "linear_saved_state")
# transmit.imaging: the received band; "tissue_harmonic" receives the second harmonic 2 f0 of
# the first-order nonlinear propagation (engine.py, docs/imaging.md).
IMAGING_MODES = {"fundamental": 1, "tissue_harmonic": 2}  # mode -> received harmonic order
MIN_SAMPLES_PER_RECEIVE_PERIOD = 4  # harmonic receive: Nyquist margin 2 at the received center
# Optional protocol keys: JSON section -> {json key: dataclass field}; the defaults below
# reproduce the original engine, and a value equal to its default is not written back.
OPTIONAL = {
    "array": {
        "elevation_profile": "elevation_profile",
        "elevation_aperture_m": "elevation_aperture_m",
    },
    "transmit": {
        "listen_guard_s": "listen_guard_s",
        "focus_depth_m": "focus_depth_m",
        "f_number": "transmit_f_number",
        "apodization": "transmit_apodization",
        "tukey_alpha": "transmit_tukey_alpha",
        "focus_model": "focus_model",
        "imaging": "imaging",
    },
    "medium": {"attenuation_model": "attenuation_model", "attenuation_power": "attenuation_power"},
    "display": {
        "depth_gain": "depth_gain",
        "exposure_reference": "exposure_reference",
        "gain_db": "gain_db",
    },
    "receive": {
        "beamformer": "beamformer",
        "apodization": "receive_apodization",
        "tukey_alpha": "receive_tukey_alpha",
        "dynamic_aperture": "receive_dynamic_aperture",
        "compounding_weights": "compounding_weights",
        "noise_db": "receive_noise_db",
        "coupling_strength": "coupling_strength",
        "coupling_seed": "coupling_seed",
        "lung_clutter_strength": "lung_clutter_strength",
        "lung_clutter_decay_m": "lung_clutter_decay_m",
        "lung_clutter_seed": "lung_clutter_seed",
        "chest_wall_haze_strength": "chest_wall_haze_strength",
        "chest_wall_haze_decay_m": "chest_wall_haze_decay_m",
        "noise_floor_db": "noise_floor_db",
        "noise_floor_post_gain_db": "noise_floor_post_gain_db",
        "low_frequency_rolloff_hz": "receive_low_frequency_rolloff_hz",
    },
    # Temporal blood decorrelation (renderer.py, flow.py): census re-seeding of flow-advected
    # blood once per B-mode frame and the Smagorinsky sub-grid velocity; 0 = off.
    "blood": {"reseed_threshold": "blood_reseed_threshold", "subgrid_constant": "blood_subgrid"},
    "numerical": {"spectrum_support": "spectrum_support"},
    "acquisition": {
        "motion_sampling": "motion_sampling",
        "image_formation": "image_formation",
        "snapshot_clock": "snapshot_clock",
        "psf_bank": "psf_bank",
    },
    "scattering": {
        "chest_muscle_texture": "chest_muscle_texture",
        "scene_fibre_anisotropy": "scene_fibre_anisotropy",
        "scene_material_ownership": "scene_material_ownership",
        "myocardial_backscatter_power": "myocardial_backscatter_power",
    },
}
SECTIONS_WITHOUT_REQUIRED_KEYS = (
    "receive",
    "blood",
    "acquisition",
    "scattering",
    "numerical",
)
ORTHOGONALITY_TOLERANCE = 1e-6


def _count(value, where, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{where}: integer >= {minimum} required")
    return value


def _vector(values, where):
    if not isinstance(values, list | tuple) or len(values) != 3:
        raise ValueError(f"{where}: three numbers required")
    return tuple(_finite(v, where) for v in values)


@dataclass(frozen=True)
class USProbe:
    """Probe pose in mesh coordinates: ``axis`` is the beam center direction (depth),
    ``lateral_axis`` the in-plane array direction (image x, to the viewer's right)."""

    origin_m: tuple
    axis: tuple
    lateral_axis: tuple

    def __post_init__(self):
        object.__setattr__(self, "origin_m", _vector(self.origin_m, "probe origin_m"))
        vectors = []
        for key in ("axis", "lateral_axis"):
            v = np.array(_vector(getattr(self, key), f"probe {key}"))
            if np.linalg.norm(v) == 0:
                raise ValueError(f"probe {key} must be nonzero")
            vectors.append(v / np.linalg.norm(v))
        if abs(float(vectors[0] @ vectors[1])) > ORTHOGONALITY_TOLERANCE:
            raise ValueError("probe axis and lateral_axis must be orthogonal")
        object.__setattr__(self, "axis", tuple(vectors[0].tolist()))
        object.__setattr__(self, "lateral_axis", tuple(vectors[1].tolist()))

    @property
    def elevation_axis(self):
        return tuple(np.cross(self.axis, self.lateral_axis).tolist())

    def rotation(self):
        """Rows are the lateral, elevation and depth axes: ``x_probe = R (x - origin)``."""
        return np.array([self.lateral_axis, self.elevation_axis, self.axis])

    def to_dict(self):
        return {
            "origin_m": list(self.origin_m),
            "axis": list(self.axis),
            "lateral_axis": list(self.lateral_axis),
        }


@dataclass(frozen=True)
class USSurfaces:
    """Interface (epicardial and endocardial) surface scatterers; disabled by default.

    ``interface_gain`` multiplies the impedance reflection coefficient and the area each
    sample represents (mm^2), so the density is a sampling resolution, not a brightness.
    ``lobe_power`` is the exponent p of the illustrative rough-surface lobe ``|n . b|^p``.
    """

    enabled: bool = False
    density_per_mm2: float = 4.0
    lobe_power: float = 2.0
    interface_gain: float = 1.0
    outside_role: str = "pericardial_surface"
    epicardium_gain: float | None = None
    endocardium_gain: float | None = None
    reflection_polarity: str = "magnitude"

    def gain_for(self, family):
        """Gain of a surface family named as in ``SurfaceScatterers.sample``: ``epicardium``,
        ``endocardium:<chamber>``; any other interface (pericardium, scene interfaces) takes
        the generic ``interface_gain``. An unset per-family gain falls back to it."""
        for prefix, value in (
            ("epicardium", self.epicardium_gain),
            ("endocardium", self.endocardium_gain),
        ):
            if family.startswith(prefix) and value is not None:
                return value
        return self.interface_gain

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("surfaces.enabled must be true or false")
        _finite(self.density_per_mm2, "surfaces.density_per_mm2", positive=True)
        _finite(self.lobe_power, "surfaces.lobe_power", nonnegative=True)
        _finite(self.interface_gain, "surfaces.interface_gain", nonnegative=True)
        _text(self.outside_role, "surfaces.outside_role")
        if self.reflection_polarity not in ("magnitude", "signed_chief_ray"):
            raise ValueError("surfaces.reflection_polarity must be magnitude or signed_chief_ray")
        if self.reflection_polarity == "signed_chief_ray" and self.lobe_power == 0:
            raise ValueError("signed_chief_ray requires surfaces.lobe_power > 0")
        for key in ("epicardium_gain", "endocardium_gain"):
            if getattr(self, key) is not None:
                _finite(getattr(self, key), f"surfaces.{key}", nonnegative=True)

    def to_dict(self):
        values = {
            "enabled": self.enabled,
            "density_per_mm2": self.density_per_mm2,
            "lobe_power": self.lobe_power,
            "interface_gain": self.interface_gain,
            "outside_role": self.outside_role,
        }
        for key in ("epicardium_gain", "endocardium_gain"):  # absent = generic gain
            if getattr(self, key) is not None:
                values[key] = getattr(self, key)
        if self.reflection_polarity != "magnitude":
            values["reflection_polarity"] = self.reflection_polarity
        return values


@dataclass(frozen=True)
class USProtocol:
    elements: int
    pitch_m: float
    center_frequency_hz: float
    fractional_bandwidth: float
    sampling_rate_hz: float
    elevation_focus_m: float
    elevation_waist_m: float
    scheme: str
    transmits: int
    virtual_source_depth_m: float
    transmit_span_deg: float
    speed_of_sound_m_s: float
    attenuation_db_cm_mhz: float
    sector_angle_deg: float
    depth_m: float
    receive_f_number: float
    samples_axial: int
    lines: int
    near_m: float
    pixels_per_mm: float
    dynamic_range_db: float
    tgc_db_per_cm: float
    exposure_percentile: float
    frame_interval_s: float
    start_time_s: float
    frames: int
    scatterers_per_mm3: float
    blood_scatterers_per_mm3: float
    probe: USProbe | None
    provenance: str
    surfaces: USSurfaces = field(default_factory=USSurfaces)
    # Optional blocks; every default reproduces the original engine and is omitted from
    # ``to_dict`` so older protocol files keep their identity.
    listen_guard_s: float = 0.0
    focus_depth_m: float = 0.0
    transmit_f_number: float = 0.0
    transmit_apodization: str = "rectangular"
    transmit_tukey_alpha: float = 0.5
    receive_apodization: str = "hanning"
    receive_tukey_alpha: float = 0.5
    receive_dynamic_aperture: bool = True
    compounding_weights: tuple | None = None
    beamformer: str = "delay_and_sum"
    attenuation_model: str = "centre_frequency"
    attenuation_power: float = 1.0
    elevation_profile: str = "gaussian_lens"
    elevation_aperture_m: float = 0.0
    depth_gain: str = "geometric"
    exposure_reference: float | None = None
    gain_db: float = 0.0
    image_formation: str = "native"
    snapshot_clock: str = "requested"
    psf_bank: str | None = None
    focus_model: str = "virtual_source"
    imaging: str = "fundamental"
    # Electronic noise (noise.py): complex white Gaussian channel noise in dB relative to the
    # phantom-calibrated tissue level (diffuse_rms_relative 1) at 5 cm; None = off.
    lung_clutter_strength: float = 0.0
    lung_clutter_decay_m: float = 0.035
    lung_clutter_seed: int = 17
    # Second instance of that operator seeded by near-field chest-wall echoes (lung_clutter.py).
    chest_wall_haze_strength: float = 0.0
    chest_wall_haze_decay_m: float = 0.02
    # Polar-IQ receiver noise (noise.polar), dB re the same tissue level at 5 cm before depth
    # gain; when set it replaces the channel noise of receive_noise_db in B-mode formation.
    noise_floor_db: float | None = None
    # Post-gain (ADC / digital-stage) noise, same reference, flat on the display (noise.py).
    noise_floor_post_gain_db: float | None = None
    coupling_strength: float = 0.0
    chest_muscle_texture: float = 0.0
    coupling_seed: int = 7
    receive_noise_db: float | None = None
    # Optional amplitude response: sin²(pi f / (2 fc)) below fc, unity above.
    # Zero retains the original spectra and protocol identity.
    receive_low_frequency_rolloff_hz: float = 0.0
    # Numerical support: reference preserves the original -45 dB truncation.
    spectrum_support: str = "reference"
    # Endpoint echo-state interpolation is optional; nearest preserves the reference.
    motion_sampling: str = "nearest"
    myocardial_backscatter_power: float = 0.0
    scene_fibre_anisotropy: bool = False
    scene_material_ownership: str = "legacy"
    blood_reseed_threshold: float = 0.0
    blood_subgrid: float = 0.0
    aberration: USAberration = field(default_factory=USAberration)
    reverberation: USReverberation = field(default_factory=USReverberation)
    realism: USRealism = field(default_factory=USRealism)
    schema: int = SCHEMA
    sha256: str = field(default="", compare=False)

    def __post_init__(self):
        if self.snapshot_clock not in ("requested", "nearest_saved"):
            raise ValueError("snapshot_clock must be requested or nearest_saved")
        if self.snapshot_clock != "requested" and (
            self.image_formation != "coherent_psf" or self.realism.temporal_mode != "frame_snapshot"
        ):
            raise ValueError("nearest_saved snapshot clock requires coherent_psf frame_snapshot")
        if self.schema != SCHEMA:
            raise ValueError("Unsupported ultrasound protocol schema")
        if self.scheme not in SCHEMES:
            raise ValueError(f"Unknown transmit scheme {self.scheme!r}; implemented: {SCHEMES}")
        for key in ("elements", "transmits", "samples_axial", "lines", "frames"):
            _count(getattr(self, key), key, 2 if key in ("samples_axial", "lines") else 1)
        for key in (
            "pitch_m",
            "center_frequency_hz",
            "sampling_rate_hz",
            "elevation_waist_m",
            "virtual_source_depth_m",
            "speed_of_sound_m_s",
            "depth_m",
            "receive_f_number",
            "pixels_per_mm",
            "dynamic_range_db",
            "frame_interval_s",
            "scatterers_per_mm3",
            "blood_scatterers_per_mm3",
        ):
            _finite(getattr(self, key), key, positive=True)
        for key in (
            "listen_guard_s",
            "elevation_focus_m",
            "attenuation_db_cm_mhz",
            "near_m",
            "transmit_span_deg",
        ):
            _finite(getattr(self, key), key, nonnegative=True)
        if self.psf_bank is not None and (not isinstance(self.psf_bank, str) or not self.psf_bank):
            raise ValueError("psf_bank must be a nonempty path string")
        _finite(self.gain_db, "gain_db")
        _finite(self.tgc_db_per_cm, "tgc_db_per_cm")
        if self.image_formation not in ("native", "coherent_psf"):
            raise ValueError("image_formation must be native or coherent_psf")
        _finite(self.start_time_s, "start_time_s")
        if not 0 < _finite(self.fractional_bandwidth, "fractional_bandwidth") <= 1.5:
            raise ValueError("fractional_bandwidth must lie in (0, 1.5]")
        if self.sampling_rate_hz < 6 * self.center_frequency_hz:
            raise ValueError("sampling_rate_hz must give at least 6 samples per carrier period")
        if not 0 < self.sector_angle_deg < 170:
            raise ValueError("sector_angle_deg must lie in (0, 170)")
        if self.near_m >= self.depth_m:
            raise ValueError("near_m must be shorter than depth_m")
        if not 50 <= _finite(self.exposure_percentile, "exposure_percentile") <= 100:
            raise ValueError("exposure_percentile must lie in [50, 100]")
        if self.exposure_reference is not None:
            _finite(self.exposure_reference, "exposure_reference", positive=True)
        if self.scheme == "diverging_wave" and self.transmit_span_deg >= self.sector_angle_deg:
            raise ValueError("transmit_span_deg must be smaller than the sector")
        if self.transmit_span_deg > self.sector_angle_deg:
            raise ValueError("transmit_span_deg must not exceed the sector")
        if not isinstance(self.aberration, USAberration):
            raise ValueError("aberration must be a USAberration")
        if not isinstance(self.reverberation, USReverberation):
            raise ValueError("reverberation must be a USReverberation")
        if not isinstance(self.realism, USRealism):
            raise ValueError("realism must be a USRealism")
        if self.aberration.delay_rms_s > 0 and self.aberration.screen_depth_m >= self.near_m:
            raise ValueError("aberration screen must precede image near_m")
        if (
            self.reverberation.strength > 0
            and round(self.reverberation.delay_s * self.sampling_rate_hz) < 1
        ):
            raise ValueError("reverberation delay must span at least one channel sample")
        self._check_optional()
        if self.probe is not None and not isinstance(self.probe, USProbe):
            raise ValueError("probe must be a USProbe or None")
        _text(self.provenance, "provenance")
        if not isinstance(self.surfaces, USSurfaces):
            raise ValueError("surfaces must be a USSurfaces")

    def _check_optional(self):
        for key, allowed in (
            ("transmit_apodization", WINDOWS),
            ("receive_apodization", WINDOWS),
            ("beamformer", tuple(BEAMFORMERS)),
            ("attenuation_model", ATTENUATION_MODELS),
            ("elevation_profile", PROFILES),
            ("depth_gain", DEPTH_GAINS),
            ("focus_model", FOCUS_MODELS),
            ("imaging", tuple(IMAGING_MODES)),
            ("motion_sampling", MOTION_SAMPLING),
            ("spectrum_support", SPECTRUM_SUPPORTS),
        ):
            if getattr(self, key) not in allowed:
                raise ValueError(f"{key} {getattr(self, key)!r} unknown; implemented: {allowed}")
        for key in ("focus_depth_m", "transmit_f_number"):
            _finite(getattr(self, key), key, nonnegative=True)
        _finite(self.elevation_aperture_m, "elevation_aperture_m", nonnegative=True)
        if self.elevation_profile == "gaussian_matrix":
            if self.elevation_aperture_m <= 0 or self.elevation_focus_m <= 0:
                raise ValueError("Gaussian matrix elevation needs positive aperture and TX focus")
            if self.harmonic != 2:
                raise ValueError("Gaussian matrix elevation currently requires tissue_harmonic")
            if self.receive_apodization != "hanning":
                raise ValueError(
                    "Gaussian matrix elevation currently qualifies only hanning receive"
                )
        elif self.elevation_aperture_m != 0:
            raise ValueError("elevation_aperture_m applies only to gaussian_matrix")
        if (
            self.harmonic > 1
            and self.sampling_rate_hz < MIN_SAMPLES_PER_RECEIVE_PERIOD * self.receive_frequency_hz
        ):
            raise ValueError(
                f"tissue_harmonic needs sampling_rate_hz >= {MIN_SAMPLES_PER_RECEIVE_PERIOD} x the "
                "received frequency 2 center_frequency_hz"
            )
        _finite(self.attenuation_power, "attenuation_power", positive=True)
        _finite(self.myocardial_backscatter_power, "myocardial_backscatter_power", nonnegative=True)
        _finite(self.coupling_strength, "receive.coupling_strength", nonnegative=True)
        if not 0 <= _finite(self.chest_muscle_texture, "scattering.chest_muscle_texture") <= 1:
            raise ValueError("scattering.chest_muscle_texture must lie in [0,1]")
        _count(self.coupling_seed, "receive.coupling_seed", minimum=0)
        if not 0 <= _finite(self.lung_clutter_strength, "receive.lung_clutter_strength") <= 2:
            raise ValueError("receive.lung_clutter_strength must lie in [0,2]")
        _finite(self.lung_clutter_decay_m, "receive.lung_clutter_decay_m", positive=True)
        _count(self.lung_clutter_seed, "receive.lung_clutter_seed", minimum=0)
        if not 0 <= _finite(self.chest_wall_haze_strength, "receive.chest_wall_haze_strength") <= 2:
            raise ValueError("receive.chest_wall_haze_strength must lie in [0,2]")
        _finite(self.chest_wall_haze_decay_m, "receive.chest_wall_haze_decay_m", positive=True)
        if (self.lung_clutter_strength or self.chest_wall_haze_strength) and (
            not self.realism.physical_transmit
            or not self.realism.receive_shadow
            or self.realism.temporal_mode != "frame_snapshot"
        ):
            raise ValueError("Lung clutter requires physical actual-material frame-snapshot B-mode")
        if self.receive_noise_db is not None:
            _finite(self.receive_noise_db, "receive.noise_db")
        if self.noise_floor_db is not None:
            _finite(self.noise_floor_db, "receive.noise_floor_db")
        if self.noise_floor_post_gain_db is not None:
            _finite(self.noise_floor_post_gain_db, "receive.noise_floor_post_gain_db")
        rolloff = _finite(
            self.receive_low_frequency_rolloff_hz,
            "receive.low_frequency_rolloff_hz",
            nonnegative=True,
        )
        if rolloff >= self.sampling_rate_hz / 2:
            raise ValueError("receive.low_frequency_rolloff_hz must be below Nyquist")
        if not 0 <= _finite(self.blood_reseed_threshold, "blood.reseed_threshold") < 1:
            raise ValueError("blood.reseed_threshold must lie in [0, 1)")
        _finite(self.blood_subgrid, "blood.subgrid_constant", nonnegative=True)
        for key in ("transmit_tukey_alpha", "receive_tukey_alpha"):
            if not 0 < _finite(getattr(self, key), key) <= 1:
                raise ValueError(f"{key} must lie in (0, 1]")
        if not isinstance(self.receive_dynamic_aperture, bool):
            raise ValueError("receive_dynamic_aperture must be true or false")
        if not isinstance(self.scene_fibre_anisotropy, bool):
            raise ValueError("scattering.scene_fibre_anisotropy must be true or false")
        if self.scene_material_ownership not in ("legacy", "replace_surround"):
            raise ValueError(
                "scattering.scene_material_ownership must be legacy or replace_surround"
            )
        if self.scheme == "focused":
            if not 0 < self.focus_depth_m <= self.depth_m:
                raise ValueError("focused transmit needs 0 < focus_depth_m <= depth_m")
            if self.transmits > self.lines:
                raise ValueError("focused transmits cannot exceed the number of lines")
        elif self.focus_depth_m != 0:
            raise ValueError("focus_depth_m applies to the focused scheme only")
        elif self.focus_model != "virtual_source":
            raise ValueError("focus_model applies to the focused scheme only")
        if self.compounding_weights is not None:
            weights = self.compounding_weights
            if not isinstance(weights, list | tuple) or len(weights) != self.transmits:
                raise ValueError("compounding_weights needs one weight per transmit")
            object.__setattr__(
                self,
                "compounding_weights",
                tuple(_finite(w, "compounding_weights", nonnegative=True) for w in weights),
            )
            if sum(self.compounding_weights) <= 0:
                raise ValueError("compounding_weights must not all be zero")

    @property
    def harmonic(self):
        """Received harmonic order: 1 (fundamental) or 2 (tissue harmonic)."""
        return IMAGING_MODES[self.imaging]

    @property
    def receive_frequency_hz(self):
        """Center of the received band: ``harmonic * center_frequency_hz``."""
        return self.harmonic * self.center_frequency_hz  # exact for the fundamental

    @property
    def receive_fractional_bandwidth(self):
        """-6 dB fractional bandwidth of the received pulse. The n-th power of the Gaussian
        transmit pulse has an absolute spectral width ``sqrt(n)`` times the fundamental's,
        centered at ``n f0``: ``fractional_bandwidth / sqrt(n)``."""
        return self.fractional_bandwidth / math.sqrt(self.harmonic)  # exact for n = 1

    @property
    def pulse_repetition_interval_s(self):
        """Depth round trip plus explicit acquisition guard (older default zero)."""
        return 2 * self.depth_m / self.speed_of_sound_m_s + self.listen_guard_s

    @property
    def element_width_m(self):
        return 0.9 * self.pitch_m

    def to_dict(self):
        values = self._core_dict()
        if self.surfaces != USSurfaces():  # files without the block keep their identity
            values["surfaces"] = self.surfaces.to_dict()
        for name, default in (("aberration", USAberration()), ("reverberation", USReverberation())):
            if getattr(self, name) != default:
                values[name] = asdict(getattr(self, name))
        if self.realism != USRealism():
            values["realism"] = self.realism.to_dict()
        for section, keys in OPTIONAL.items():
            for key, name in keys.items():
                value = getattr(self, name)
                if value != DEFAULTS[name]:
                    values.setdefault(section, {})[key] = (
                        list(value) if isinstance(value, tuple) else value
                    )
        return values

    def _core_dict(self):
        return {
            "schema": self.schema,
            "array": {
                "elements": self.elements,
                "pitch_m": self.pitch_m,
                "center_frequency_hz": self.center_frequency_hz,
                "fractional_bandwidth": self.fractional_bandwidth,
                "sampling_rate_hz": self.sampling_rate_hz,
                "elevation_focus_m": self.elevation_focus_m,
                "elevation_waist_m": self.elevation_waist_m,
            },
            "transmit": {
                "scheme": self.scheme,
                "transmits": self.transmits,
                "virtual_source_depth_m": self.virtual_source_depth_m,
                "transmit_span_deg": self.transmit_span_deg,
            },
            "medium": {
                "speed_of_sound_m_s": self.speed_of_sound_m_s,
                "attenuation_db_cm_mhz": self.attenuation_db_cm_mhz,
            },
            "sector_angle_deg": self.sector_angle_deg,
            "depth_m": self.depth_m,
            "receive_f_number": self.receive_f_number,
            "image": {
                "samples_axial": self.samples_axial,
                "lines": self.lines,
                "near_m": self.near_m,
                "pixels_per_mm": self.pixels_per_mm,
            },
            "display": {
                "dynamic_range_db": self.dynamic_range_db,
                "tgc_db_per_cm": self.tgc_db_per_cm,
                "exposure_percentile": self.exposure_percentile,
            },
            "frame_interval_s": self.frame_interval_s,
            "start_time_s": self.start_time_s,
            "frames": self.frames,
            "scatterers_per_mm3": self.scatterers_per_mm3,
            "blood_scatterers_per_mm3": self.blood_scatterers_per_mm3,
            "probe": None if self.probe is None else self.probe.to_dict(),
            "provenance": self.provenance,
        }

    def identity(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_dict(cls, values, sha256=""):
        _keys(
            values,
            (
                "schema",
                "array",
                "transmit",
                "medium",
                "sector_angle_deg",
                "depth_m",
                "receive_f_number",
                "image",
                "display",
                "frame_interval_s",
                "start_time_s",
                "frames",
                "scatterers_per_mm3",
                "blood_scatterers_per_mm3",
                "probe",
                "provenance",
            ),
            ("surfaces", "aberration", "reverberation", "realism", *SECTIONS_WITHOUT_REQUIRED_KEYS),
            "ultrasound protocol",
        )
        flat = {}
        sections = {
            "array": (
                "elements",
                "pitch_m",
                "center_frequency_hz",
                "fractional_bandwidth",
                "sampling_rate_hz",
                "elevation_focus_m",
                "elevation_waist_m",
            ),
            "transmit": ("scheme", "transmits", "virtual_source_depth_m", "transmit_span_deg"),
            "medium": ("speed_of_sound_m_s", "attenuation_db_cm_mhz"),
            "image": ("samples_axial", "lines", "near_m", "pixels_per_mm"),
            "display": ("dynamic_range_db", "tgc_db_per_cm", "exposure_percentile"),
        }
        for section, keys in sections.items():
            _keys(values[section], keys, tuple(OPTIONAL.get(section, ())), section)
            flat.update({k: v for k, v in values[section].items() if k in keys})
            for key, name in OPTIONAL.get(section, {}).items():
                if key in values[section]:
                    flat[name] = values[section][key]
        for section in SECTIONS_WITHOUT_REQUIRED_KEYS:
            if section in values:
                _keys(values[section], (), tuple(OPTIONAL[section]), section)
                for key, name in OPTIONAL[section].items():
                    if key in values[section]:
                        flat[name] = values[section][key]
        flat.update(
            {
                k: v
                for k, v in values.items()
                if k not in sections
                and k
                not in (
                    "surfaces",
                    "aberration",
                    "reverberation",
                    "realism",
                    *SECTIONS_WITHOUT_REQUIRED_KEYS,
                )
            }
        )
        if "surfaces" in values:
            _keys(
                values["surfaces"],
                ("enabled", "density_per_mm2", "lobe_power", "interface_gain", "outside_role"),
                ("epicardium_gain", "endocardium_gain", "reflection_polarity"),
                "surfaces",
            )
            flat["surfaces"] = USSurfaces(**values["surfaces"])
        for name, factory in (("aberration", USAberration), ("reverberation", USReverberation)):
            if name in values:
                _keys(values[name], (), tuple(f.name for f in fields(factory)), name)
                flat[name] = factory(**values[name])
        if "realism" in values:
            flat["realism"] = USRealism.from_dict(values["realism"])
        probe = flat["probe"]
        if probe is not None:
            _keys(probe, ("origin_m", "axis", "lateral_axis"), (), "probe")
            flat["probe"] = USProbe(**probe)
        return cls(**flat, sha256=sha256)


DEFAULTS = {f.name: f.default for f in fields(USProtocol) if f.default is not MISSING}


def load_protocol(path):
    data = Path(path).read_bytes()
    return USProtocol.from_dict(json.loads(data), hashlib.sha256(data).hexdigest())
