"""Frozen 2D Cartesian cine MR protocol (schema 1)."""

import hashlib
import json
from dataclasses import MISSING, asdict, dataclass, field
from pathlib import Path

import numpy as np

from cardioforger.imaging.materials import FIELD_STRENGTHS_T, _finite, _keys, _text
from cardioforger.imaging.mr.effects import (
    MRAcquisition,
    MRChemicalShift,
    MRExcitation,
    MRFatSpectrum,
    MRPhaseFold,
    MRRFInterference,
    MRRhythm,
    MRSusceptibility,
)
from cardioforger.imaging.mr.pulmonary import PulmonarySpec
from cardioforger.imaging.mr.pulse_sequence import PulseSequence

SCHEMA = 1
SEQUENCES = ("bssfp", "bssfp_flow", "pc", "pulse")  # keys of signal.SIGNAL_MODELS
FLOW_SEQUENCES = ("bssfp_flow",)  # need a ``flow`` block (Eulerian factors); pc: optional
FLOW_SOURCE_SEQUENCES = (
    "bssfp_flow",
    "pc",
    "pulse",
)  # sequences that read saved fluid velocity fields
BLOOD_MODELS = ("eulerian", "lagrangian")
PC_DIRECTIONS = ("through_plane", "readout", "phase")
COIL_GEOMETRIES = ("uniform", "gaussian", "loop")
INITIAL_STATES = ("steady_state_in_slab", "fresh")
SEED_DOMAINS = ("first_field", "union")
ORTHOGONALITY_TOLERANCE = 1e-6


def _vector(values, where):
    if not isinstance(values, list | tuple) or len(values) != 3:
        raise ValueError(f"{where}: three numbers required")
    return tuple(_finite(v, where) for v in values)


@dataclass(frozen=True)
class MRPlane:
    """Slice center and in-plane frame in scanner (mesh) coordinates, metres.

    ``normal`` is the slice-selection direction, ``readout_axis`` the frequency-encode
    direction; the phase-encode direction is ``normal x readout_axis``. Both vectors are
    normalized on construction and must be orthogonal to each other.
    """

    center_m: tuple
    normal: tuple
    readout_axis: tuple

    def __post_init__(self):
        centre = _vector(self.center_m, "plane center_m")
        vectors = []
        for key in ("normal", "readout_axis"):
            v = np.array(_vector(getattr(self, key), f"plane {key}"))
            length = np.linalg.norm(v)
            if length == 0:
                raise ValueError(f"plane {key} must be nonzero")
            vectors.append(v / length)
        if abs(float(vectors[0] @ vectors[1])) > ORTHOGONALITY_TOLERANCE:
            raise ValueError("plane normal and readout_axis must be orthogonal")
        object.__setattr__(self, "center_m", centre)
        object.__setattr__(self, "normal", tuple(vectors[0].tolist()))
        object.__setattr__(self, "readout_axis", tuple(vectors[1].tolist()))

    @property
    def phase_axis(self):
        return tuple(np.cross(self.normal, self.readout_axis).tolist())

    def to_dict(self):
        return {
            "center_m": list(self.center_m),
            "normal": list(self.normal),
            "readout_axis": list(self.readout_axis),
        }


@dataclass(frozen=True)
class MRFlow:
    """Illustrative first-order flow parameters of ``bssfp_flow`` (assumed, not derived).

    ``t_inflow_s``: seconds of approach to steady state that fresh inflowing blood replaces
    (stand-in for the transient bSSFP approach, not a Bloch solution). ``v_dephase_m_s``:
    in-voxel velocity spread at which the signal falls to 1/e (not derived from gradient
    waveforms).
    """

    t_inflow_s: float
    v_dephase_m_s: float

    def __post_init__(self):
        _finite(self.t_inflow_s, "flow t_inflow_s", positive=True)
        _finite(self.v_dephase_m_s, "flow v_dephase_m_s", positive=True)

    def to_dict(self):
        return {"t_inflow_s": self.t_inflow_s, "v_dephase_m_s": self.v_dephase_m_s}


def _block(cls, values, where):
    """Build a frozen block dataclass from a JSON object (unknown or missing keys rejected)."""
    fields = cls.__dataclass_fields__
    required = [k for k, f in fields.items() if f.default is MISSING]
    _keys(values, required, [k for k in fields if k not in required], where)
    return cls(**values)


def _count(value, where, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{where}: integer >= {minimum} required")


@dataclass(frozen=True)
class MRLagrangian:
    """Declared parameters of the Lagrangian blood-spin model (``blood_model = "lagrangian"``).

    ``density_per_voxel``: particles per cell of the saved flow grid, seeded at the start in
    the fluid mask of the first flow field (``seed_domain = "first_field"``) or in the union of
    all fields' masks ("union", the original model). ``substeps``: RK2 steps per saved flow
    interval. ``catalysation``: extra pulses before the first readout. ``initial_state``:
    particles in the slab at their first pulse start from the bSSFP steady state, the rest from
    M0 ("steady_state_in_slab"), or all from M0 ("fresh", a transient approach); the same rule
    applies to re-seeded particles. ``reseed_threshold``: at every saved flow time, census
    blocks of the fluid whose blood-particle count is below this fraction of the seeded density
    are refilled to it with new particles (inflow at open boundaries, regions a moving wall
    uncovers); 0 disables re-seeding. ``seed``: particle seeding. ``budget_bytes``: device
    memory budget per particle chunk.
    """

    density_per_voxel: float
    seed: int
    substeps: int = 2
    catalysation: int = 0
    initial_state: str = "steady_state_in_slab"
    budget_bytes: int = 1 << 30
    seed_domain: str = "first_field"
    reseed_threshold: float = 0.25

    def __post_init__(self):
        _finite(self.density_per_voxel, "lagrangian density_per_voxel", positive=True)
        for key, minimum in (
            ("seed", 0),
            ("substeps", 1),
            ("catalysation", 0),
            ("budget_bytes", 1),
        ):
            _count(getattr(self, key), f"lagrangian {key}", minimum)
        if self.initial_state not in INITIAL_STATES:
            raise ValueError(f"lagrangian initial_state must be one of {INITIAL_STATES}")
        if self.seed_domain not in SEED_DOMAINS:
            raise ValueError(f"lagrangian seed_domain must be one of {SEED_DOMAINS}")
        _finite(self.reseed_threshold, "lagrangian reseed_threshold")
        if not 0 <= self.reseed_threshold < 1:
            raise ValueError("lagrangian reseed_threshold must be in [0, 1)")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class CineHistorySpec:
    """Experimental periodic segmented cine with transported RF/gradient history.

    Source period is phases * phase_duration_s, beginning at start_time_s.
    Full flip-angle startup RF pulses run for startup_cycles before acquisition.
    No older Eulerian inflow/dephasing factors apply. Source sampling and transport
    grid controls are numerical approximations, not physiological calibration.
    """

    lines_per_segment: int = 10
    startup_cycles: int = 2
    source_step_s: float = 0.02
    transport_margin_m: float = 0.006
    block_pulses: int = 16
    checkpoint_history: bool = True
    zero_fill_factor: int = 1
    """Reconstruction only: the acquired k-space is zero-padded symmetrically about its centre to
    ``factor`` times the samples in each direction before the inverse transform (sinc
    interpolation of the image; the acquisition, noise and k-space are unchanged, no new
    information). 1 is the plain reconstruction."""

    def __post_init__(self):
        for key, minimum in (
            ("lines_per_segment", 1),
            ("startup_cycles", 0),
            ("block_pulses", 1),
            ("zero_fill_factor", 1),
        ):
            _count(getattr(self, key), f"cine_history {key}", minimum)
        _finite(self.source_step_s, "cine_history source_step_s", positive=True)
        _finite(self.transport_margin_m, "cine_history transport_margin_m", nonnegative=True)
        if not isinstance(self.checkpoint_history, bool):
            raise ValueError("cine_history checkpoint_history must be boolean")

    def to_dict(self):
        values = asdict(self)
        if (
            self.zero_fill_factor == 1
        ):  # the plain reconstruction is not recorded: unchanged records
            del values["zero_fill_factor"]
        return values


@dataclass(frozen=True)
class MRPhaseContrast:
    """Velocity encoding of ``sequence = "pc"``: phase = pi v_enc / venc (reference encoding 0).

    ``direction``: the encoded velocity component, "through_plane" (slice normal), "readout"
    or "phase" (in-plane axes of the plane).
    """

    venc_m_s: float
    direction: str

    def __post_init__(self):
        _finite(self.venc_m_s, "pc venc_m_s", positive=True)
        if self.direction not in PC_DIRECTIONS:
            raise ValueError(f"pc direction must be one of {PC_DIRECTIONS}")

    def to_dict(self):
        return asdict(self)

    def axis(self, plane):
        return {
            "through_plane": plane.normal,
            "readout": plane.readout_axis,
            "phase": plane.phase_axis,
        }[self.direction]


@dataclass(frozen=True)
class MRCoils:
    """Analytic receive array: ``count`` coils on a ring in the slab plane around its center.

    geometry "uniform": one coil of sensitivity 1 (``count`` must be 1). "gaussian": real
    Gaussian lobes of width ``sigma_m`` centered on the ring. "loop": circular loops of radius
    ``loop_radius_m`` on the ring, axis pointing at the ring center, complex sensitivity from the
    Biot-Savart field (B1-, transverse to ``b0_axis``). ``acceleration`` keeps every R-th
    phase-encode line (plus ``acs_lines`` center lines); the reconstruction is zero-filling only.
    Optional ``shading_correction`` applies s/RSS(s)**strength before acquisition;
    0 preserves the reference, 1 gives unit RSS. Channel noise is unchanged.
    """

    count: int = 1
    geometry: str = "uniform"
    ring_radius_m: float | None = None
    ring_start_deg: float = 0.0
    sigma_m: float | None = None
    loop_radius_m: float | None = None
    b0_axis: tuple = (0.0, 0.0, 1.0)
    acceleration: int = 1
    acs_lines: int = 0
    shading_correction: float = 0.0

    def __post_init__(self):
        for key, minimum in (("count", 1), ("acceleration", 1), ("acs_lines", 0)):
            _count(getattr(self, key), f"coils {key}", minimum)
        if self.geometry not in COIL_GEOMETRIES:
            raise ValueError(f"coils geometry must be one of {COIL_GEOMETRIES}")
        _finite(self.shading_correction, "coils shading_correction")
        if not 0 <= self.shading_correction <= 1:
            raise ValueError("coils shading_correction must be in [0, 1]")
        _finite(self.ring_start_deg, "coils ring_start_deg")
        b0 = np.array(_vector(list(self.b0_axis), "coils b0_axis"))
        if np.linalg.norm(b0) == 0:
            raise ValueError("coils b0_axis must be nonzero")
        object.__setattr__(self, "b0_axis", tuple((b0 / np.linalg.norm(b0)).tolist()))
        needed = {"uniform": (), "gaussian": ("ring_radius_m", "sigma_m"),
                  "loop": ("ring_radius_m", "loop_radius_m")}[self.geometry]  # fmt: skip
        for key in ("ring_radius_m", "sigma_m", "loop_radius_m"):
            value = getattr(self, key)
            if key in needed:
                _finite(value, f"coils {key}", positive=True)
            elif value is not None:
                raise ValueError(f"coils {key} is not used by geometry {self.geometry!r}")
        if self.geometry == "uniform" and self.count != 1:
            raise ValueError("a uniform coil geometry has exactly one channel")

    @property
    def trivial(self):
        """One uniform channel without acceleration: the older single-channel path."""
        return self.count == 1 and self.geometry == "uniform" and self.acceleration == 1

    def to_dict(self):
        out = asdict(self)
        if self.shading_correction == 0:
            out.pop("shading_correction")
        out["b0_axis"] = list(self.b0_axis)
        return out


@dataclass(frozen=True)
class MROffResonance:
    """Declared B0 field map in Hz: offset + linear + quadratic terms and/or a loaded map.

    Coordinates (u, v, w) are metres from the plane center along readout, phase and slice
    normal axes: f = offset_hz + linear . (u, v, w) + quadratic . (u^2, v^2, w^2) (+ map).
    ``map_path`` is an npz with ``field_hz`` (nx, ny, nz), ``origin_m`` (center of cell 0) and
    ``spacing_m`` in scanner coordinates; trilinear, zero outside.
    """

    offset_hz: float = 0.0
    linear_hz_per_m: tuple = (0.0, 0.0, 0.0)
    quadratic_hz_per_m2: tuple = (0.0, 0.0, 0.0)
    map_path: str | None = None

    def __post_init__(self):
        _finite(self.offset_hz, "off_resonance offset_hz")
        for key in ("linear_hz_per_m", "quadratic_hz_per_m2"):
            object.__setattr__(self, key, _vector(list(getattr(self, key)), key))
        if self.map_path is not None:
            _text(self.map_path, "off_resonance map_path")

    @property
    def is_zero(self):
        return (
            self.offset_hz == 0
            and not any(self.linear_hz_per_m)
            and not any(self.quadratic_hz_per_m2)
            and self.map_path is None
        )

    def to_dict(self):
        out = asdict(self)
        out["linear_hz_per_m"] = list(self.linear_hz_per_m)
        out["quadratic_hz_per_m2"] = list(self.quadratic_hz_per_m2)
        return out


@dataclass(frozen=True)
class MRProtocol:
    sequence: str
    field_t: float
    tr_ms: float
    te_ms: float
    flip_deg: float
    matrix: tuple  # (ny phase-encode lines, nx readout samples)
    fov_m: tuple  # (phase-encode, readout) in metres
    slice_thickness_m: float
    slice_subsamples: int
    plane: MRPlane | None  # None: must be supplied (for example derived) before rendering
    phases: int
    start_time_s: float
    phase_duration_s: float
    views_per_segment: int
    noise_relative: float
    provenance: str
    flow: MRFlow | None = None  # Eulerian factors: required for bssfp_flow, optional for pc
    blood_model: str = "eulerian"  # "lagrangian" needs a ``lagrangian`` block
    lagrangian: MRLagrangian | None = None
    pc: MRPhaseContrast | None = None  # required for (and only valid with) sequence "pc"
    coils: MRCoils | None = None  # None: one uniform channel
    off_resonance: MROffResonance | None = None  # None: on resonance everywhere
    chemical_shift: MRChemicalShift | None = None
    susceptibility: MRSusceptibility | None = None
    excitation: MRExcitation | None = None
    acquisition: MRAcquisition | None = None
    pulmonary: PulmonarySpec | None = None
    cine_history: CineHistorySpec | None = None
    pulse_sequence: PulseSequence | None = None
    phase_fold: MRPhaseFold | None = None
    rf_interference: MRRFInterference | None = None
    rhythm: MRRhythm | None = None
    fat_spectrum: MRFatSpectrum | None = None
    declared_timing: dict | None = None  # a declared deviation of the cine clock (request timing)
    schema: int = SCHEMA
    sha256: str = field(default="", compare=False)

    def __post_init__(self):
        if self.schema != SCHEMA:
            raise ValueError("Unsupported MR protocol schema")
        if self.sequence not in SEQUENCES:
            raise ValueError(f"Unknown sequence {self.sequence!r}; implemented: {SEQUENCES}")
        if self.field_t not in FIELD_STRENGTHS_T:
            raise ValueError(f"field_t must be one of {FIELD_STRENGTHS_T}")
        for key in ("tr_ms", "te_ms", "slice_thickness_m", "phase_duration_s"):
            _finite(getattr(self, key), key, positive=True)
        if self.te_ms >= self.tr_ms:
            raise ValueError("te_ms must be shorter than tr_ms")
        if not 0 < _finite(self.flip_deg, "flip_deg") <= 180:
            raise ValueError("flip_deg must lie in (0, 180]")
        _finite(self.start_time_s, "start_time_s")
        _finite(self.noise_relative, "noise_relative", nonnegative=True)
        if len(self.matrix) != 2 or len(self.fov_m) != 2:
            raise ValueError("matrix is (ny, nx) and fov_m is (phase, readout) in metres")
        for count in (*self.matrix, self.slice_subsamples, self.phases, self.views_per_segment):
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError(
                    "matrix, slice_subsamples, phases, views_per_segment: integers >= 1"
                )
        for size in self.fov_m:
            _finite(size, "fov_m", positive=True)
        if self.cine_history is None and self.views_per_segment != self.matrix[0]:
            raise ValueError(
                "views_per_segment must equal ny: segmented multi-beat acquisition is not "
                "implemented (all lines of a phase share one phase window)"
            )
        if self.plane is not None and not isinstance(self.plane, MRPlane):
            raise ValueError("plane must be an MRPlane or None")
        _text(self.provenance, "provenance")
        if self.blood_model not in BLOOD_MODELS:
            raise ValueError(f"blood_model must be one of {BLOOD_MODELS}")
        lagrangian = self.blood_model == "lagrangian"
        if lagrangian:
            if self.sequence not in FLOW_SOURCE_SEQUENCES:
                raise ValueError(
                    f"blood_model 'lagrangian' needs a sequence in {FLOW_SOURCE_SEQUENCES}"
                )
            if not isinstance(self.lagrangian, MRLagrangian):
                raise ValueError("blood_model 'lagrangian' requires a lagrangian block")
            if self.flow is not None:
                raise ValueError(
                    "The Eulerian flow block is not used by the lagrangian blood model"
                )
        else:
            if self.lagrangian is not None:
                raise ValueError("A lagrangian block is only valid for blood_model 'lagrangian'")
            if self.sequence in FLOW_SEQUENCES:
                if self.cine_history is None and not isinstance(self.flow, MRFlow):
                    raise ValueError(f"sequence {self.sequence!r} requires a flow block")
            elif self.flow is not None and self.sequence != "pc":
                raise ValueError(f"A flow block is only valid for sequences {FLOW_SEQUENCES}")
        for key in ("phase_fold", "rf_interference", "rhythm", "fat_spectrum"):
            if getattr(self, key) is not None and (
                self.cine_history is None or self.pulse_sequence is not None
            ):
                raise ValueError(f"{key} requires the continuous bSSFP cine history protocol")
        if self.fat_spectrum is not None and (
            self.chemical_shift is None or not self.chemical_shift.enabled
        ):
            raise ValueError("fat_spectrum requires the chemical_shift effect to be enabled")
        if (self.sequence == "pc") != (self.pc is not None):
            raise ValueError("A pc block is required for, and only valid with, sequence 'pc'")
        for key, cls in (
            ("coils", MRCoils),
            ("off_resonance", MROffResonance),
            ("chemical_shift", MRChemicalShift),
            ("susceptibility", MRSusceptibility),
            ("excitation", MRExcitation),
            ("acquisition", MRAcquisition),
            ("pulmonary", PulmonarySpec),
            ("cine_history", CineHistorySpec),
            ("pulse_sequence", PulseSequence),
            ("phase_fold", MRPhaseFold),
            ("rf_interference", MRRFInterference),
            ("rhythm", MRRhythm),
            ("fat_spectrum", MRFatSpectrum),
        ):
            if getattr(self, key) is not None and not isinstance(getattr(self, key), cls):
                raise ValueError(f"{key} must be a {cls.__name__} or None")
        if (self.sequence == "pulse") != (self.pulse_sequence is not None):
            raise ValueError("sequence pulse requires an explicit pulse_sequence program")
        if self.pulse_sequence is not None and self.cine_history is None:
            raise ValueError("pulse_sequence requires continuous source history")
        if self.cine_history is not None:
            if self.sequence not in ("bssfp_flow", "pulse") or self.blood_model != "eulerian":
                raise ValueError("cine_history requires Eulerian bssfp_flow")
            if self.flow is not None:
                raise ValueError("cine_history replaces the legacy flow inflow/dephasing block")
            if self.views_per_segment not in (self.matrix[0], self.cine_history.lines_per_segment):
                raise ValueError(
                    "cine_history views_per_segment must equal ny or lines_per_segment"
                )
            if self.cine_history.lines_per_segment > self.matrix[0]:
                raise ValueError("cine_history lines_per_segment must not exceed ny")
            if (
                self.pulse_sequence is None
                and self.cine_history.lines_per_segment * self.tr_ms * 1e-3
                > self.phase_duration_s + 1e-12
            ):
                raise ValueError("cine_history segment does not fit within a cine phase")
        if self.declared_timing is not None:
            declared = self.declared_timing
            lines = None if self.cine_history is None else self.cine_history.lines_per_segment
            fixed = {"fixed_until_s", "pinned_fixed_until_s"}
            keys = {"phase_duration_s", "lines_per_segment", "pinned_phase_duration_s"}
            if (
                not isinstance(declared, dict)
                or set(declared) not in (keys, keys | fixed)
                or declared["phase_duration_s"] != self.phase_duration_s
                or declared["lines_per_segment"] != lines
                or (
                    "fixed_until_s" in declared
                    and (
                        self.rhythm is None
                        or declared["fixed_until_s"] != self.rhythm.fixed_until_s
                    )
                )
            ):
                raise ValueError(
                    "declared_timing must name the phase_duration_s, lines_per_segment (and "
                    "rhythm fixed_until_s) the protocol actually holds, with the pinned duration"
                )
        if self.pulmonary is not None and (
            self.blood_model != "eulerian" or not self.needs_flow_source
        ):
            raise ValueError("pulmonary surrogate requires Eulerian bssfp_flow or pc")
        if self.coils is not None and self.coils.acceleration > 1:
            ny = self.matrix[0]
            if self.coils.acs_lines > ny or self.coils.acceleration > ny:
                raise ValueError("coils acceleration and acs_lines must not exceed ny")

        if self.excitation is not None and self.flip_deg * self.excitation.maximum > 180:
            raise ValueError("excitation maximum permits flip above 180 degrees")
        if self.acquisition is not None:
            if (
                self.cine_history is None
                and self.matrix[0] * self.tr_ms * 1e-3 > self.phase_duration_s + 1e-12
            ):
                raise ValueError("acquisition needs at least ny TRs per phase")
            cycles = self.phase_duration_s / (self.tr_ms * 1e-3)
            if self.cine_history is None and abs(cycles - round(cycles)) > 1e-8:
                raise ValueError("acquisition phase duration must be an integer number of TRs")
            half = self.acquisition.readout_duration_ms / 2
            if half >= min(self.te_ms, self.tr_ms - self.te_ms):
                raise ValueError("readout must fit between RF pulses, centred on TE")

    @property
    def needs_flow_source(self):
        """True when saved fluid velocity fields (``--flow``) are required."""
        return self.sequence in FLOW_SOURCE_SEQUENCES

    @property
    def line_times_offset_s(self):
        """Acquisition time of phase-encode line k relative to the phase start."""
        if self.acquisition is not None:
            return (np.arange(self.matrix[0]) * self.tr_ms + self.te_ms) * 1e-3
        return self.phase_duration_s * np.arange(self.matrix[0]) / self.matrix[0]

    def to_dict(self):
        optional = {
            "flow": self.flow,
            "lagrangian": self.lagrangian,
            "pc": self.pc,
            "coils": self.coils,
            "off_resonance": self.off_resonance,
            "chemical_shift": self.chemical_shift,
            "susceptibility": self.susceptibility,
            "excitation": self.excitation,
            "acquisition": self.acquisition,
            "pulmonary": self.pulmonary,
            "cine_history": self.cine_history,
            "pulse_sequence": self.pulse_sequence,
            "phase_fold": self.phase_fold,
            "rf_interference": self.rf_interference,
            "rhythm": self.rhythm,
            "fat_spectrum": self.fat_spectrum,
        }
        extra = {k: v.to_dict() for k, v in optional.items() if v is not None}
        if self.blood_model != "eulerian":
            extra["blood_model"] = self.blood_model
        if self.declared_timing is not None:
            extra["declared_timing"] = dict(self.declared_timing)
        return {
            **extra,
            "schema": self.schema,
            "sequence": self.sequence,
            "field_t": self.field_t,
            "tr_ms": self.tr_ms,
            "te_ms": self.te_ms,
            "flip_deg": self.flip_deg,
            "matrix": list(self.matrix),
            "fov_m": list(self.fov_m),
            "slice_thickness_m": self.slice_thickness_m,
            "slice_subsamples": self.slice_subsamples,
            "plane": None if self.plane is None else self.plane.to_dict(),
            "phases": self.phases,
            "start_time_s": self.start_time_s,
            "phase_duration_s": self.phase_duration_s,
            "views_per_segment": self.views_per_segment,
            "noise_relative": self.noise_relative,
            "provenance": self.provenance,
        }

    def identity(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_dict(cls, values, sha256=""):
        optional = (
            "flow",
            "blood_model",
            "lagrangian",
            "pc",
            "coils",
            "off_resonance",
            "chemical_shift",
            "susceptibility",
            "excitation",
            "acquisition",
            "pulmonary",
            "cine_history",
            "pulse_sequence",
            "phase_fold",
            "rf_interference",
            "rhythm",
            "fat_spectrum",
            "declared_timing",
        )
        keys = [k for k in cls.__dataclass_fields__ if k not in ("sha256", "schema", *optional)]
        _keys(values, [*keys, "schema"], optional, "MR protocol")
        values = dict(values)
        flow = values.get("flow")
        if flow is not None:
            _keys(flow, ("t_inflow_s", "v_dephase_m_s"), (), "flow")
            flow = MRFlow(**flow)
        values["flow"] = flow
        for key, cls_ in (
            ("lagrangian", MRLagrangian),
            ("pc", MRPhaseContrast),
            ("coils", MRCoils),
            ("off_resonance", MROffResonance),
            ("chemical_shift", MRChemicalShift),
            ("susceptibility", MRSusceptibility),
            ("excitation", MRExcitation),
            ("acquisition", MRAcquisition),
            ("pulmonary", PulmonarySpec),
            ("cine_history", CineHistorySpec),
            ("pulse_sequence", PulseSequence),
            ("phase_fold", MRPhaseFold),
            ("rf_interference", MRRFInterference),
            ("rhythm", MRRhythm),
            ("fat_spectrum", MRFatSpectrum),
        ):
            if values.get(key) is not None:
                values[key] = (
                    PulseSequence.from_dict(values[key])
                    if cls_ is PulseSequence
                    else _block(cls_, values[key], key)
                )
        plane = values["plane"]
        if plane is not None:
            _keys(plane, ("center_m", "normal", "readout_axis"), (), "plane")
            plane = MRPlane(**plane)
        values["plane"] = plane
        for key in ("matrix", "fov_m"):
            if not isinstance(values[key], list | tuple):
                raise ValueError(f"{key}: two numbers required")
            values[key] = tuple(values[key])
        return cls(**values, sha256=sha256)


def load_protocol(path, *, run=None, case=None, anatomy=None, vessel_flow=None):
    """Load a protocol; a relative ``off_resonance.map_path`` is resolved against the file."""
    data = Path(path).read_bytes()
    values = json.loads(data)
    if run is not None:
        from .defaults import bind_sources

        bind_sources(values, run=run, case=case, anatomy=anatomy)
    block = values.get("off_resonance")
    if isinstance(block, dict) and isinstance(block.get("map_path"), str):
        resolved = (Path(path).resolve().parent / block["map_path"]).resolve()
        values["off_resonance"] = {**block, "map_path": str(resolved)}
    if isinstance(values.get("pulmonary"), dict):
        for key in ("waveforms", "tree_directory"):
            if values["pulmonary"][key] in ("@prepared", "@record"):
                raise ValueError("Current MR default requires source run and prepared anatomy")
            values["pulmonary"][key] = str(
                (Path(path).resolve().parent / values["pulmonary"][key]).resolve()
            )
    if vessel_flow is not None:
        if not isinstance(values.get("pulmonary"), dict):
            raise ValueError("a vessel flow record needs the pulmonary/connected-vessel protocol")
        values["pulmonary"]["vessel_flow"] = str(Path(vessel_flow).resolve())
    return MRProtocol.from_dict(values, hashlib.sha256(data).hexdigest())
