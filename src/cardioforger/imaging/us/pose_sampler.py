"""Sample named ultrasound probe poses with graded variability on the fixed US anatomy.

Named views (PLAX, A4C, A2C, A3C, A5C) are anchored to native landmarks of the
pinned source frame (apex, mitral/tricuspid/aortic centers, LV/RV cavities) and
positioned on the skin of the prepared ``us`` anatomical model. Variation is
physical probe handling, never image warping: sliding the array across the
skin (left/right and to another intercostal level, re-aimed at the view target),
pressing it into the body (less tissue on the path), and tilting the beam in the
two out-of-plane directions. Every candidate is audited on the unchanged
anatomy: the canonical central-ray contact check plus a sampled fan of
contact-to-heart paths. Nothing here renders; poses feed the shared runner.
"""

import copy
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from cardioforger.anatomy.labels import PROBE_TARGET_HEART
from cardioforger.anatomy.model import AnatomicalModel, Position
from cardioforger.core.hashing import file_sha256
from cardioforger.imaging.parts import CHAMBER_SURFACES
from cardioforger.imaging.scene.probe_contact import contact_geometry_checks
from cardioforger.imaging.us.protocol import USProbe

VIEWS = ("PLAX", "A4C", "A2C", "A3C", "A5C")
APICAL = ("A4C", "A2C", "A3C", "A5C")
SHIFTS = ("lateral", "intercostal", "inward", "tilt_lateral", "tilt_elevation", "joint")
NATIVE_HEART = PROBE_TARGET_HEART
STEP_MM = 0.25
PLAX_TARGET_FRACTION = 0.15  # along mitral center -> apex; basal enough to hold LVOT/aorta/LA
PLAX_SEARCH_MM = 60.0  # left parasternal patch half-width around the anatomical line
APICAL_SEARCH_MM = 30.0
PARASTERNAL_CLEARANCE_MM = 10.0  # PLAX contacts stay this far on the apex side of the midline
# Imaging depth per view: apical views need the atria (requested 21 cm); PLAX keeps 18 cm.
VIEW_DEPTH_MM = {"PLAX": 180.0, "A4C": 210.0, "A2C": 210.0, "A3C": 210.0, "A5C": 210.0}
OUTSIDE = 65535
AIR, LUNG, BONE, HEART, OTHER, UNKNOWN = range(6)


@dataclass(frozen=True)
class FaceSpec:
    """The probe face as the audit sees it.

    The active aperture footprint lies on the plane through the pose origin, normal to the beam
    axis. ``lateral_half_mm`` is half the active array (elements x pitch / 2);
    ``elevation_half_mm`` is half the elevation extent of the lens (the 1/e aperture radius of the
    protocol's elevation focus and waist, ``lambda F / (pi w)``). ``tolerance_mm`` is the existing
    central-ray contact tolerance (``probe_contact.contact_geometry_checks``: skin within 1 mm of
    the contact). The face is pressed into the skin by the pose's inward offset exactly as the
    central ray model does, so only air in front of an element counts, never skin behind it.
    ``spacing_mm`` is the element-grid step of the audit (about one label voxel); the skin itself
    is read from the label volume at ``STEP_MM``.
    """

    lateral_half_mm: float
    elevation_half_mm: float
    tolerance_mm: float = 1.0
    spacing_mm: float = 1.5
    reach_mm: float = 30.0

    @classmethod
    def from_protocol(cls, protocol, **kwargs):
        """Footprint of the array and lens of a protocol dictionary (``array`` block)."""
        array = protocol["array"]
        wavelength = (
            protocol.get("medium", {}).get("speed_of_sound_m_s", 1540.0)
            / array["center_frequency_hz"]
        )
        lateral = array["elements"] * array["pitch_m"] / 2
        elevation = wavelength * array["elevation_focus_m"] / (np.pi * array["elevation_waist_m"])
        return cls(lateral * 1e3, elevation * 1e3, **kwargs)

    def grid(self):
        n = max(int(np.ceil(self.lateral_half_mm / self.spacing_mm)), 1)
        m = max(int(np.ceil(self.elevation_half_mm / self.spacing_mm)), 1)
        lateral = np.linspace(-self.lateral_half_mm, self.lateral_half_mm, 2 * n + 1)
        elevation = np.linspace(-self.elevation_half_mm, self.elevation_half_mm, 2 * m + 1)
        a, b = np.meshgrid(lateral, elevation, indexing="ij")
        return a.ravel(), b.ravel()


@dataclass(frozen=True)
class Level:
    """Physical handling amplitudes; a level is a band above the previous one."""

    name: str
    translate_mm: float
    inward_mm: float
    tilt_deg: float


LEVELS = {
    "low": Level("low", 5.0, 3.0, 3.0),
    "medium": Level("medium", 12.0, 8.0, 8.0),
    "high": Level("high", 25.0, 15.0, 15.0),
}
LEVEL_ORDER = ("low", "medium", "high")


@dataclass(frozen=True)
class Shift:
    """One probe handling perturbation relative to a nominal view pose.

    ``lateral_mm`` slides the array along its lateral (image left/right) direction
    on the skin, ``intercostal_mm`` along the body's cranial direction (positive is
    cranial, i.e. a higher intercostal level), both re-aimed at the view target.
    ``inward_mm`` presses the origin into the body along the beam. Tilts rotate
    the beam about the elevation axis (in-plane sweep) and about the lateral axis
    (out-of-plane sweep; anterior tilt of apical views causes foreshortening).
    """

    kind: str
    level: str
    lateral_mm: float = 0.0
    intercostal_mm: float = 0.0
    inward_mm: float = 0.0
    tilt_lateral_deg: float = 0.0
    tilt_elevation_deg: float = 0.0


@dataclass(frozen=True)
class Pose:
    """Probe pose in prepared-volume millimetres, before conversion to native metres."""

    origin_mm: np.ndarray
    axis: np.ndarray
    lateral: np.ndarray
    target_mm: np.ndarray
    contact_mm: np.ndarray

    @property
    def elevation(self):
        return np.cross(self.axis, self.lateral)


def unit(v):
    v = np.asarray(v, float)
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("Zero-length direction")
    return v / norm


def unit_rows(v):
    v = np.atleast_2d(np.asarray(v, float))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def orthogonal(v, axis):
    return unit(np.asarray(v, float) - np.asarray(axis) * (np.asarray(v, float) @ axis))


def rotation(axis, degrees):
    """Rodrigues rotation matrices; ``axis`` (..., 3) and ``degrees`` (...) broadcast."""
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    angle = np.deg2rad(np.asarray(degrees, float))
    zero = np.zeros_like(axis[..., 0])
    cross = np.stack(
        [
            np.stack([zero, -axis[..., 2], axis[..., 1]], -1),
            np.stack([axis[..., 2], zero, -axis[..., 0]], -1),
            np.stack([-axis[..., 1], axis[..., 0], zero], -1),
        ],
        -2,
    )
    sin, cos = np.sin(angle)[..., None, None], (1 - np.cos(angle))[..., None, None]
    return np.eye(3) + sin * cross + cos * (cross @ cross)


@dataclass(frozen=True)
class Landmarks:
    """Native cardiac landmarks transported to the prepared US position (mm)."""

    apex: np.ndarray
    mitral: np.ndarray
    tricuspid: np.ndarray
    aortic: np.ndarray
    lv: np.ndarray
    rv: np.ndarray
    cranial: np.ndarray

    @property
    def long(self):
        """Unit apex-to-base direction (beam direction of apical views)."""
        return unit(self.mitral - self.apex)

    def to_dict(self):
        return {k: np.asarray(v).tolist() for k, v in asdict(self).items()}


def load_source_frame(model, path):
    """The pinned saved geometry the model was fitted from; identity checked."""
    path = Path(path)
    expected = model.document["source_frame"]["source_frame_sha256"]
    if file_sha256(path) != expected:
        raise ValueError("Source frame differs from the anatomical model's pinned geometry")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def find_source_frame(model):
    """Locate the pinned source frame beside the model without trusting its name."""
    expected = model.document["source_frame"]["source_frame_sha256"]
    for name, digest in model.document.get("files", {}).items():
        if digest != expected:
            continue
        candidate = Path(name)
        if not candidate.is_absolute():
            candidate = model.path.parent / candidate
        if candidate.is_file() and file_sha256(candidate) == expected:
            return candidate.resolve()
    for folder in (model.path.parent, model.path.parent.parent):
        for candidate in sorted(folder.glob("*.npz")):
            if file_sha256(candidate) == expected:
                return candidate
    raise FileNotFoundError("Pinned source frame not found beside the anatomical model")


def landmarks(model, arrays, position=Position.US):
    context = model.context
    case = context.case
    native = arrays["position"]
    tri, sid = case["triangles"], case["surface_ids"]
    cavity = {
        name: native[np.unique(tri[sid == value])].mean(0)
        for name, value in CHAMBER_SURFACES.items()
    }
    labels = case["parameters"][:, 10].astype(int)
    if "valve_aortic_position_m" in arrays:
        aortic = arrays["valve_aortic_position_m"].mean(0)
    else:
        aortic = native[np.unique(case["cells"][labels == 35])].mean(0)
    lv = native[np.unique(tri[sid == CHAMBER_SURFACES["LV"]])]
    mitral = arrays["valve_mitral_position_m"].mean(0)
    axis = np.linalg.svd(lv - lv.mean(0), full_matrices=False)[2][0]
    axis *= np.sign(axis @ (lv.mean(0) - mitral))
    apex = lv[np.argmax((lv - lv.mean(0)) @ axis)]
    tricuspid = arrays["valve_tricuspid_position_m"].mean(0)
    points = np.array([apex, mitral, tricuspid, aortic, cavity["LV"], cavity["RV"]])
    volume = model.native_to_volume(points, position)
    # Cranial is the prepared grid's +z (CT convention); checked against vertebrae.
    cranial = np.array([0.0, 0.0, 1.0])
    return Landmarks(*volume, cranial)


class PoseSampler:
    """Fast skin-contact window search and graded pose variation on one fixed anatomy.

    The sampler only queries the immutable prepared label volume (CPU); it never
    moves tissue, fits a chest or alters the heart pose.
    """

    def __init__(
        self,
        model,
        arrays,
        *,
        position=Position.US,
        sector_deg=60.0,
        depth_mm=None,
        nominal_inward_mm=10.0,
        face=None,
        face_bin_mm=None,
        frame_arrays=None,
    ):
        """``frame_arrays``: the saved frames of the beat the views are used for (the same arrays as
        ``arrays``, one per frame). The nominal pose and every gate read the pinned source frame;
        with these frames each audited pose also records whether the apex stays inside the sector
        and imaging depth in every frame (``apex_in_sector_every_frame``), and ``unknown`` without.
        ``face`` (a ``FaceSpec``) adds the full-aperture contact measure to every audited pose.
        With ``face_bin_mm`` the nominal window also prefers the least air under the face: among
        windows no more obstructed than the existing ranking's choice, the worst air of the
        window's views is quantized to bins of this width (lower bin first) and the existing
        ranking decides inside a bin, so a window already in the lowest bin is selected as before.
        """
        self.face = face
        self.face_bin_mm = None if face_bin_mm is None else float(face_bin_mm)
        if self.face_bin_mm is not None and (face is None or not self.face_bin_mm > 0):
            raise ValueError("A face-air preference needs a face footprint and a positive bin")
        self.contact_candidates = {}
        self.nominal_inward_mm = float(nominal_inward_mm)
        if not np.isfinite(self.nominal_inward_mm) or self.nominal_inward_mm < 0:
            raise ValueError("Finite nonnegative nominal inward offset required")
        self.model = model
        self.position = Position(position)
        self.marks = landmarks(model, arrays, self.position)
        self.frame_marks = (
            None
            if frame_arrays is None
            else tuple(landmarks(model, frame, self.position) for frame in frame_arrays)
        )
        self.sector_deg = float(sector_deg)
        if depth_mm is None:
            self.depth_mm = dict(VIEW_DEPTH_MM)
        elif isinstance(depth_mm, dict):
            self.depth_mm = {v: float(depth_mm[v]) for v in VIEWS}
        else:
            self.depth_mm = dict.fromkeys(VIEWS, float(depth_mm))
        self.midline_x = self._sternum_x()
        self._apical_window = None
        classes = model.document["classes"]
        self._category = np.full(65536, OTHER, np.uint8)
        self._category[OUTSIDE] = UNKNOWN
        self._category[0] = AIR
        for code, value in classes.items():
            if value["category"] == "lung":
                self._category[int(code)] = LUNG
            elif value["category"] == "bone":
                self._category[int(code)] = BONE
            elif value["category"] == "air":
                self._category[int(code)] = AIR
        self._category[list(NATIVE_HEART)] = HEART
        self._check_cranial()

    def depth(self, view):
        return self.depth_mm[view]

    # -- anatomy queries -------------------------------------------------------------
    def categories(self, points_mm):
        return self._category[self.model.query_volume(np.asarray(points_mm, float), self.position)]

    def _sternum_x(self):
        """Sternal midline (volume x, mm) from the fitted chest mesh; None without one."""
        chest = getattr(self.model.context, "chest", None)
        if chest is None or "Sternum" not in chest.names:
            return None
        if not hasattr(chest, "tri"):
            return self._asset_sternum_x()  # a layered model has no chest mesh
        label = chest.names.index("Sternum")
        triangles = chest.tri[(chest.front == label) | (chest.back == label)]
        if not len(triangles):
            return None
        return float(chest.chest_v_ct[np.unique(triangles)][:, 0].mean())

    def _asset_sternum_x(self):
        """Sternal midline from the sternum surface points of a layered model's chest asset."""
        code = next(
            (int(k) for k, v in self.model.document["classes"].items() if v["name"] == "Sternum"),
            None,
        )
        prep = self.model.chest_asset().npz("us_prep.npz")
        where = np.flatnonzero(prep["bone_codes"] == code)
        if code is None or not len(where):
            return None
        first = int(where[0])
        offsets = prep["bone_offsets"]
        return float(prep["bone_points_mm"][offsets[first] : offsets[first + 1], 0].mean())

    def _check_cranial(self):
        """The cranial axis must separate the aortic root (above) from the apex (below)."""
        marks = self.marks
        if (marks.aortic - marks.apex) @ marks.cranial <= 0:
            raise ValueError("Prepared grid +z is not cranial for this anatomy")

    def skin_entries(self, starts_mm, direction, *, reach_mm=80.0):
        """Nearest skin entry per start for beams traveling along ``direction``.

        An entry is an air-to-tissue transition traversed in the beam direction, so a
        start inside the body finds the skin behind the probe, never the far side.
        Returns entry points (N, 3), signed distances from the starts (negative when
        the skin lies behind) and a validity mask: false when the ray never leaves
        air inside coverage or runs outside the prepared volume between start and skin.
        """
        direction = unit(direction)
        starts = np.atleast_2d(np.asarray(starts_mm, float))
        depth = np.arange(-reach_mm, reach_mm, STEP_MM)
        points = starts[:, None, :] + depth[None, :, None] * direction
        cats = self.categories(points.reshape(-1, 3)).reshape(len(starts), len(depth))
        tissue = (cats != AIR) & (cats != UNKNOWN)
        entering = tissue & np.concatenate(
            [np.zeros((len(starts), 1), bool), cats[:, :-1] == AIR], 1
        )
        cost = np.where(entering, abs(depth)[None, :], np.inf)
        index = cost.argmin(1)
        valid = np.isfinite(cost[np.arange(len(starts)), index])
        zero = int(np.argmin(abs(depth)))
        columns = np.arange(len(depth))[None, :]
        span = (columns >= np.minimum(zero, index)[:, None]) & (
            columns <= np.maximum(zero, index)[:, None]
        )
        valid &= ~((cats == UNKNOWN) & span).any(1)
        return starts + depth[index][:, None] * direction, depth[index], valid

    def skin_entry(self, start_mm, direction, *, reach_mm=80.0):
        """One-start form of ``skin_entries``: ``(entry_mm, distance)`` or ``None``."""
        entries, distances, valid = self.skin_entries([start_mm], direction, reach_mm=reach_mm)
        return (entries[0], float(distances[0])) if valid[0] else None

    def ray_paths(self, origins_mm, directions, *, depth_mm, step_mm=STEP_MM):
        """Lung/bone chord lengths before the first heart hit, per ray (mm).

        ``origins_mm`` is one point or one point per ray; ``directions`` are unit rays.
        """
        directions = np.atleast_2d(directions)
        origins = np.broadcast_to(np.atleast_2d(origins_mm), directions.shape)
        depth = np.arange(0.0, depth_mm, step_mm)
        points = origins[:, None, :] + depth[None, :, None] * directions[:, None, :]
        cats = self.categories(points.reshape(-1, 3)).reshape(len(directions), len(depth))
        heart = cats == HEART
        first = np.where(heart.any(1), heart.argmax(1), len(depth))
        before = np.arange(len(depth))[None, :] < first[:, None]
        lung = ((cats == LUNG) & before).sum(1) * step_mm
        bone = ((cats == BONE) & before).sum(1) * step_mm
        unknown = ((cats == UNKNOWN) & before).any(1)
        return lung, bone, heart.any(1), unknown, first * step_mm

    def fan(self, pose, view, *, lines=15, elevations=(-2.0, 0.0, 2.0)):
        """Sampled contact-to-heart paths across the sector; a diagnostic, not an aperture."""
        angles = np.linspace(-self.sector_deg / 2, self.sector_deg / 2, lines)
        directions = [
            rotation(pose.lateral, phi) @ rotation(pose.elevation, theta) @ pose.axis
            for phi in elevations
            for theta in angles
        ]
        lung, bone, reached, unknown, depth = self.ray_paths(
            pose.origin_mm, np.array(directions), depth_mm=self.depth(view)
        )
        obstructed = (lung + bone) > 0
        return {
            "rays": len(directions),
            "heart_reached_fraction": float(reached.mean()),
            "obstructed_fraction": float(obstructed.mean()),
            "lung_fraction": float((lung > 0).mean()),
            "bone_fraction": float((bone > 0).mean()),
            "mean_lung_path_mm": float(lung.mean()),
            "mean_bone_path_mm": float(bone.mean()),
            "outside_coverage": bool(unknown.any()),
            "median_heart_depth_mm": float(np.median(depth[reached])) if reached.any() else None,
            "scope": "Sampled geometric lines in the sector; not an acoustic TX/RX audit.",
        }

    # -- full-aperture contact -----------------------------------------------------------
    def face_points(self, origins, axes, laterals):
        """Element positions (N, M, 3) of the footprint on the face plane of each pose."""
        origins, axes, laterals = (
            np.atleast_2d(np.asarray(x, float)) for x in (origins, axes, laterals)
        )
        a, b = self.face.grid()
        elevations = np.cross(axes, laterals)
        return (
            origins[:, None, :]
            + a[None, :, None] * laterals[:, None, :]
            + b[None, :, None] * elevations[:, None, :]
        )

    def face_gaps(self, origins, axes, laterals):
        """Per element of each pose: air before tissue along the beam axis, in millimetres.

        Returns ``(gap, pressed, valid)`` of shape (N, M). ``gap`` is the air path from the face
        plane to the first tissue ahead (0 when the element already lies in tissue, as when the
        pose presses the face into the skin); ``pressed`` is the depth of tissue behind that
        element's face plane (0 in air); ``valid`` is false when the element's path leaves the
        prepared coverage or finds no tissue within ``face.reach_mm``.
        """
        points = self.face_points(origins, axes, laterals)
        n, m = points.shape[:2]
        axes = unit_rows(axes)
        reach = self.face.reach_mm
        depth = np.arange(-reach, reach, STEP_MM)
        zero = int(np.argmin(abs(depth)))
        flat = points.reshape(-1, 3)
        direction = np.repeat(axes, m, axis=0)
        samples = flat[:, None, :] + depth[None, :, None] * direction[:, None, :]
        cats = self.categories(samples.reshape(-1, 3)).reshape(len(flat), len(depth))
        tissue = (cats != AIR) & (cats != UNKNOWN)
        columns = np.arange(len(depth))[None, :]
        ahead = tissue & (columns >= zero)
        first = np.where(ahead.any(1), ahead.argmax(1), len(depth))
        inside = tissue[:, zero]
        found = first < len(depth)
        gap = np.where(
            inside, 0.0, np.where(found, depth[np.minimum(first, len(depth) - 1)], reach)
        )
        span = (columns >= zero) & (columns <= np.minimum(first, len(depth) - 1)[:, None])
        unknown = ((cats == UNKNOWN) & span).any(1) | (cats[:, zero] == UNKNOWN)
        air_behind = (cats == AIR) & (columns <= zero)
        last_air = np.where(air_behind.any(1), len(depth) - 1 - air_behind[:, ::-1].argmax(1), -1)
        pressed = np.where(
            inside & (last_air >= 0), depth[zero] - depth[np.maximum(last_air, 0)], 0.0
        )
        pressed = np.where(inside & (last_air < 0), reach, pressed)
        valid = (inside | found) & ~unknown
        return gap.reshape(n, m), pressed.reshape(n, m), valid.reshape(n, m)

    def summarise_face(self, gap, pressed, valid):
        """Contact measure of one pose from its element gaps (rows of ``face_gaps``)."""
        face = self.face
        a, b = face.grid()
        distance = np.where(gap > 0, gap, -pressed)  # skin ahead of the face (+) or behind it (-)
        ok = valid
        tilt = [None, None]
        if ok.sum() >= 3:
            design = np.stack([a[ok], b[ok], np.ones(ok.sum())], 1)
            slope = np.linalg.lstsq(design, distance[ok], rcond=None)[0]
            tilt = [float(np.degrees(np.arctan(slope[0]))), float(np.degrees(np.arctan(slope[1])))]
        worst = float(gap[ok].max()) if ok.any() else None
        invalid = int((~ok).sum())
        within = bool(invalid == 0 and worst is not None and worst <= face.tolerance_mm)
        return {
            "within_tolerance": within,
            "tolerance_mm": face.tolerance_mm,
            "footprint_mm": {
                "lateral_half": face.lateral_half_mm,
                "elevation_half": face.elevation_half_mm,
            },
            "elements_sampled": len(ok),
            "invalid_elements": invalid,
            "max_air_path_mm": worst,
            "p95_air_path_mm": float(np.percentile(gap[ok], 95)) if ok.any() else None,
            "mean_air_path_mm": float(gap[ok].mean()) if ok.any() else None,
            "image_plane_max_air_path_mm": (
                float(gap[ok & (abs(b) < 1e-9)].max()) if (ok & (abs(b) < 1e-9)).any() else None
            ),
            "fraction_in_air": float((gap[ok] > 0).mean()) if ok.any() else None,
            "fraction_gap_over_tolerance": float((gap[ok] > face.tolerance_mm).mean())
            if ok.any()
            else None,
            "max_pressed_mm": float(pressed[ok].max()) if ok.any() else None,
            "face_to_skin_tilt_lateral_deg": tilt[0],
            "face_to_skin_tilt_elevation_deg": tilt[1],
            "face_to_skin_tilt_deg": None if tilt[0] is None else float(np.hypot(tilt[0], tilt[1])),
            "scope": "Air path per element along the beam axis on the label volume; skin read at "
            f"{STEP_MM} mm steps (label voxels about 1 mm); tissue is not deformed.",
        }

    def face_contact(self, pose):
        """The full-aperture contact record of one pose (``None`` without a face footprint)."""
        if self.face is None:
            return None
        gap, pressed, valid = self.face_gaps(pose.origin_mm, pose.axis, pose.lateral)
        return self.summarise_face(gap[0], pressed[0], valid[0])

    def pose_at(self, view, contact_mm):
        """The nominal pose of ``view`` through a skin contact (the pose ``nominal`` builds)."""
        target, _approach, hint = self.view_frame(view)
        pose = self.aim(
            contact_mm, target, hint, inward_mm=self.nominal_inward_mm if view in APICAL else 0.0
        )
        return self.tilt(pose, elevation_deg=self.a5c_tilt(pose)) if view == "A5C" else pose

    def air_bin(self, worst_air_mm):
        """Preference bin of a worst air path; unknown air (``None``) ranks after every bin."""
        if worst_air_mm is None:
            return 10**6
        return int(np.floor(worst_air_mm / self.face_bin_mm + 1e-9))

    def apex_in_sector(self, view, pose, apex=None):
        """The audit's apex check, unchanged: apex inside the sector and the imaging depth (of the
        source frame, or of ``apex`` when given)."""
        rel = (self.marks.apex if apex is None else apex) - pose.origin_mm
        depth = rel @ pose.axis
        in_plane = np.degrees(np.arctan2(rel @ pose.lateral, depth))
        return bool(abs(in_plane) <= self.sector_deg / 2 and 0 < depth <= self.depth(view))

    def apex_in_sector_every_frame(self, view, pose):
        """The apex check over every frame given at construction: ``passed`` when the apex stays
        inside in all of them, ``failed`` (with the frame indices outside) otherwise, ``unknown``
        when no frames were given (the gate then reads the source frame only)."""
        if not self.frame_marks:
            return {
                "verdict": "unknown",
                "reason": "no frames of the beat were given; the gate reads the source frame only",
            }
        outside = [
            k
            for k, marks in enumerate(self.frame_marks)
            if not self.apex_in_sector(view, pose, marks.apex)
        ]
        return {
            "verdict": "failed" if outside else "passed",
            "frames": len(self.frame_marks),
            "frames_outside": outside,
        }

    def plane_checks(self, view, pose, a4c):
        """Named-view plane conventions of the apical views (the ones the sampler tests pin).

        A4C holds the LV to the viewer's right; A2C is orthogonal to the A4C plane with the
        anterior wall to the right; A3C keeps the aortic root within 3 mm of the plane and A5C
        the aortic valve center within 0.5 mm.
        """
        m = self.marks
        off = abs((m.aortic - pose.origin_mm) @ pose.elevation)
        if view == "A4C":
            return bool(pose.lateral @ (m.lv - m.rv) > 0)
        if view == "A2C":
            return bool(
                abs(pose.lateral @ a4c.lateral) < 0.2 and pose.lateral @ (m.aortic - m.mitral) > 0
            )
        if view == "A3C":
            return bool(off < 3.0)
        if view == "A5C":
            return bool(off < 0.5)
        raise ValueError(f"No plane convention for {view}")

    def _view_checks(self, group, contact):
        """Per view of a window: does the pose still show the named view (apical views only)?"""
        poses = {v: self.pose_at(v, contact) for v in group}
        if group == (group[0],) and group[0] not in APICAL:
            return {v: {"apex_in_sector": None, "plane": None} for v in group}
        return {
            v: {
                "apex_in_sector": self.apex_in_sector(v, p),
                "plane": self.plane_checks(v, p, poses["A4C"]),
            }
            for v, p in poses.items()
        }

    def _prefer_by_face(self, view, tier, contacts, score, old):
        """Window with the lowest air bin among the windows that still show the named view.

        ``tier`` holds the usable windows no more obstructed than ``old`` (the existing ranking's
        choice). For the apical group every view of a window must keep its apex in the sector
        and its plane convention; PLAX has no apex requirement. ``old`` always stays a candidate,
        so it is kept when nothing better exists. The four apical views share one window and are
        judged by the worst of them; ties inside a bin go to the existing order.
        """
        group = APICAL if view in APICAL else (view,)
        order = tier[np.argsort(score[tier], kind="stable")]
        checks = {int(k): self._view_checks(group, contacts[k]) for k in order}

        def shows_view(k):
            return all(
                (c["apex_in_sector"] is not False) and (c["plane"] is not False)
                for c in checks[int(k)].values()
            )

        stages = {
            "no_more_obstructed": len(order),
            "apex_in_sector": sum(
                all(c["apex_in_sector"] is not False for c in checks[int(k)].values())
                for k in order
            ),
            "plane_convention": sum(
                all(c["plane"] is not False for c in checks[int(k)].values()) for k in order
            ),
        }
        eligible = [k for k in order if shows_view(k) or int(k) == old]
        stages["show_the_view"] = sum(shows_view(k) for k in order)
        rows = []
        for first in range(0, len(eligible), 8):
            batch = eligible[first : first + 8]
            flat = [self.pose_at(v, contacts[k]) for k in batch for v in group]
            gap, pressed, valid = self.face_gaps(
                np.array([p.origin_mm for p in flat]),
                np.array([p.axis for p in flat]),
                np.array([p.lateral for p in flat]),
            )
            for i, k in enumerate(batch):
                records = {
                    v: self.summarise_face(*(x[i * len(group) + j] for x in (gap, pressed, valid)))
                    for j, v in enumerate(group)
                }
                airs = [r["max_air_path_mm"] for r in records.values()]
                worst = None if None in airs else max(airs)
                rows.append(
                    {
                        "window": int(k),
                        "score": float(score[k]),
                        "contact_mm": contacts[k].tolist(),
                        "worst_air_mm": worst,
                        "bin": self.air_bin(worst),
                        "shows_the_view": bool(shows_view(k)),
                        "view_checks": checks[int(k)],
                        "views": records,
                    }
                )
        lowest = min(r["bin"] for r in rows)
        chosen = next(r for r in rows if r["bin"] == lowest)
        old_row = next(r for r in rows if r["window"] == old)
        stages["lower_air_bin_than_old"] = sum(r["bin"] < old_row["bin"] for r in rows)
        stages["audited_for_air"] = len(rows)
        position = next(i for i, r in enumerate(rows) if r["window"] == chosen["window"])
        self.contact_candidates[view] = {
            "rule": "among windows no more obstructed than the existing ranking's choice that keep "
            "the named view (apex in sector and plane conventions, apical views), the lowest "
            "face-air bin; the existing ranking decides within a bin; the existing choice is "
            "always a candidate",
            "bin_mm": self.face_bin_mm,
            "group": list(group),
            "stages": stages,
            "old_choice": {
                "contact_mm": old_row["contact_mm"],
                "worst_air_mm": old_row["worst_air_mm"],
                "bin": old_row["bin"],
                "shows_the_view": old_row["shows_the_view"],
            },
            "old_choice_kept": chosen["window"] == old,
            "selected_bin": lowest,
            "selected_worst_air_mm": chosen["worst_air_mm"],
            "selected_rank_in_existing_order": position,
            "selected_contact_mm": chosen["contact_mm"],
            "selected_views": chosen["views"],
            "selected_view_checks": chosen["view_checks"],
            "passed_over": [
                {k: r[k] for k in ("score", "contact_mm", "worst_air_mm", "bin")}
                for r in rows[:position]
            ],
        }
        return int(chosen["window"])

    # -- nominal views ------------------------------------------------------------------
    def view_frame(self, view):
        """Target, approach direction and plane lateral direction of a named view."""
        m = self.marks
        if view not in VIEWS:
            raise ValueError(f"Unknown view {view!r}; expected one of {VIEWS}")
        if view == "PLAX":
            long = m.long
            up = orthogonal(m.aortic - m.mitral, long)
            # Basal target just below the mitral annulus: from a left parasternal window
            # the beam then holds the MV, LVOT/aortic root and the LA behind the aorta.
            target = m.mitral + (m.apex - m.mitral) * PLAX_TARGET_FRACTION
            lateral = long  # apex to the viewer's left, base and aorta to the right
            return target, up, lateral
        target = m.mitral
        approach = -m.long
        across = orthogonal(m.lv - m.rv, m.long)
        if view in ("A4C", "A5C"):
            lateral = across
        elif view == "A3C":
            lateral = orthogonal(m.aortic - m.mitral, m.long)
        else:  # A2C: through the long axis, orthogonal to the four-chamber plane
            lateral = unit(np.cross(m.long, across))
            if lateral @ (m.aortic - m.mitral) < 0:
                lateral = -lateral  # anterior wall to the viewer's right
        return target, approach, lateral

    def aim(self, contact_mm, target_mm, lateral_hint, *, inward_mm=0.0):
        axis = unit(np.asarray(target_mm) - contact_mm)
        lateral = orthogonal(lateral_hint, axis)
        origin = np.asarray(contact_mm) + inward_mm * axis
        return Pose(origin, axis, lateral, np.asarray(target_mm, float), np.asarray(contact_mm))

    def a5c_tilt(self, pose):
        """Anterior out-of-plane tilt that brings the aortic valve center into the plane."""
        rel = self.marks.aortic - pose.contact_mm
        return float(np.degrees(np.arctan2(rel @ pose.elevation, rel @ pose.axis)))

    def nominal(self, view, *, search_mm=None, step_mm=4.0, lines=9):
        """Best clear skin window near the anatomical line of the named view.

        Candidate contacts form a skin patch around the anatomical line; each is
        re-aimed at the view target and scored by the fraction of in-plane sampled
        lines meeting lung or bone before the heart, with a small pull toward the
        anatomical line. All candidates are evaluated in two batched label queries.
        PLAX candidates stay left of the sternal midline (left parasternal window);
        the apical views share one apical window found for A4C and differ by roll
        (and the A5C anterior tilt), as a sonographer rotates one transducer.
        """
        target, approach, lateral_hint = self.view_frame(view)
        if view in APICAL and view != "A4C":
            if self._apical_window is None:
                self._apical_window = self.nominal("A4C", step_mm=step_mm, lines=lines).contact_mm
            pose = self.aim(
                self._apical_window, target, lateral_hint, inward_mm=self.nominal_inward_mm
            )
            return self.tilt(pose, elevation_deg=self.a5c_tilt(pose)) if view == "A5C" else pose
        if search_mm is None:
            search_mm = PLAX_SEARCH_MM if view == "PLAX" else APICAL_SEARCH_MM
        entry = self.skin_entry(target, -approach, reach_mm=200.0)
        if entry is None:
            raise ValueError(f"No skin entry on the {view} anatomical line")
        axis0 = unit(approach)
        u = orthogonal(lateral_hint, axis0)
        v = np.cross(axis0, u)
        offsets = np.arange(-search_mm, search_mm + step_mm / 2, step_mm)
        du, dv = np.meshgrid(offsets, offsets, indexing="ij")
        du, dv = du.ravel(), dv.ravel()
        starts = entry[0] + du[:, None] * u + dv[:, None] * v
        contacts, _, valid = self.skin_entries(starts, -approach)
        if view == "PLAX" and self.midline_x is not None:
            side = np.sign(self.marks.apex[0] - self.midline_x)  # the patient's left
            valid &= side * (contacts[:, 0] - self.midline_x) > PARASTERNAL_CLEARANCE_MM
        contacts, du, dv = contacts[valid], du[valid], dv[valid]
        if not len(contacts):
            raise ValueError(f"No skin contact in the {view} window region")
        axes = target - contacts
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        laterals = lateral_hint - axes * (axes @ lateral_hint)[:, None]
        laterals /= np.linalg.norm(laterals, axis=1, keepdims=True)
        elevations = np.cross(axes, laterals)
        if view == "A5C":
            rel = self.marks.aortic - contacts
            tilt = np.degrees(np.arctan2((rel * elevations).sum(1), (rel * axes).sum(1)))
            axes = np.einsum("nij,nj->ni", rotation(laterals, -tilt), axes)
        angles = np.linspace(-self.sector_deg / 2, self.sector_deg / 2, lines)
        turns = rotation(elevations[:, None, :], angles[None, :])  # (N, lines, 3, 3)
        directions = np.einsum("nlij,nj->nli", turns, axes)
        origins = np.repeat(contacts, lines, axis=0)
        lung, bone, reached, unknown, _ = self.ray_paths(
            origins, directions.reshape(-1, 3), depth_mm=self.depth(view), step_mm=1.0
        )
        shape = (len(contacts), lines)
        obstructed = ((lung + bone) > 0).reshape(shape).mean(1)
        usable = ~unknown.reshape(shape).any(1) & (reached.reshape(shape).mean(1) >= 0.5)
        if not usable.any():
            raise ValueError(f"No skin window reaches the heart for {view}")
        score = np.where(usable, obstructed + 0.1 * np.hypot(du, dv) / search_mm, np.inf)
        best = int(score.argmin())
        if self.face_bin_mm is not None:
            obstruction = obstructed.round(9)
            tier = np.flatnonzero(usable & (obstruction <= obstruction[best] + 1e-9))
            best = self._prefer_by_face(view, tier, contacts, score, best)
        pose = self.aim(
            contacts[best],
            target,
            lateral_hint,
            inward_mm=self.nominal_inward_mm if view in APICAL else 0.0,
        )
        if view == "A5C":
            pose = self.tilt(pose, elevation_deg=self.a5c_tilt(pose))
        return pose

    # -- perturbations -------------------------------------------------------------------
    def tilt(self, pose, *, lateral_deg=0.0, elevation_deg=0.0):
        """Rotate the beam about the contact: lateral tilt about the elevation axis,
        elevation tilt about the lateral axis (positive toward +elevation)."""
        world = rotation(pose.lateral, -elevation_deg) @ rotation(pose.elevation, lateral_deg)
        axis = unit(world @ pose.axis)
        lateral = orthogonal(world @ pose.lateral, axis)
        inward = (pose.origin_mm - pose.contact_mm) @ pose.axis
        return Pose(pose.contact_mm + inward * axis, axis, lateral, pose.target_mm, pose.contact_mm)

    def shifted(self, view, nominal, shift):
        """Apply one handling perturbation and re-aim slid contacts at the view target."""
        approach = -nominal.axis
        lateral_t = orthogonal(nominal.lateral, approach)
        cranial_t = orthogonal(self.marks.cranial, approach)
        start = nominal.contact_mm + shift.lateral_mm * lateral_t + shift.intercostal_mm * cranial_t
        found = self.skin_entry(start, -approach)
        if found is None:
            return None
        pose = self.aim(
            found[0],
            nominal.target_mm,
            nominal.lateral,
            inward_mm=float((nominal.origin_mm - nominal.contact_mm) @ nominal.axis)
            + shift.inward_mm,
        )
        if view == "A5C":
            pose = self.tilt(pose, elevation_deg=self.a5c_tilt(pose))
        return self.tilt(
            pose, lateral_deg=shift.tilt_lateral_deg, elevation_deg=shift.tilt_elevation_deg
        )

    def draw_shift(self, kind, level, rng):
        """Single-axis shifts take a magnitude in the level band; joint draws fill the box."""
        if kind not in SHIFTS:
            raise ValueError(f"Unknown shift kind {kind!r}")
        hi = LEVELS[level]
        index = LEVEL_ORDER.index(level)
        lo = LEVELS[LEVEL_ORDER[index - 1]] if index else Level("none", 0.0, 0.0, 0.0)

        def band(low, high):
            return float(rng.uniform(low, high) * rng.choice([-1.0, 1.0]))

        if kind == "joint":
            return Shift(
                kind,
                level,
                lateral_mm=float(rng.uniform(-hi.translate_mm, hi.translate_mm)),
                intercostal_mm=float(rng.uniform(-hi.translate_mm, hi.translate_mm)),
                inward_mm=float(rng.uniform(0.0, hi.inward_mm)),
                tilt_lateral_deg=float(rng.uniform(-hi.tilt_deg, hi.tilt_deg)),
                tilt_elevation_deg=float(rng.uniform(-hi.tilt_deg, hi.tilt_deg)),
            )
        if kind == "lateral":
            return Shift(kind, level, lateral_mm=band(lo.translate_mm, hi.translate_mm))
        if kind == "intercostal":
            return Shift(kind, level, intercostal_mm=band(lo.translate_mm, hi.translate_mm))
        if kind == "inward":
            return Shift(kind, level, inward_mm=float(rng.uniform(lo.inward_mm, hi.inward_mm)))
        if kind == "tilt_lateral":
            return Shift(kind, level, tilt_lateral_deg=band(lo.tilt_deg, hi.tilt_deg))
        return Shift(kind, level, tilt_elevation_deg=band(lo.tilt_deg, hi.tilt_deg))

    # -- records --------------------------------------------------------------------------
    def probe(self, pose):
        origin = self.model.volume_to_native(pose.origin_mm[None], self.position)[0]
        axis = self.model.volume_to_native((pose.origin_mm + pose.axis)[None], self.position)[0]
        lateral = self.model.volume_to_native((pose.origin_mm + pose.lateral)[None], self.position)
        axis = unit(axis - origin)
        lateral = orthogonal(lateral[0] - origin, axis)
        return USProbe(tuple(origin), tuple(axis), tuple(lateral))

    def describe(self, view, pose, shift=None):
        """Audit one pose on the unchanged anatomy and record its geometry."""
        marks = self.marks
        probe = self.probe(pose)
        try:
            central = contact_geometry_checks(
                self.model,
                self.probe(replace(pose, origin_mm=pose.contact_mm)),
                position=self.position,
            )
        except ValueError as error:  # no skin entry or heart on the central ray
            return {
                "view": view,
                "shift": None if shift is None else asdict(shift),
                "status": "rejected",
                "reason": str(error),
                "probe": probe.to_dict(),
            }
        fan = self.fan(pose, view)
        face_contact = self.face_contact(pose)
        rel = marks.apex - pose.origin_mm
        depth = rel @ pose.axis
        inward = float((pose.origin_mm - pose.contact_mm) @ pose.axis)
        status = "rejected" if central["outside_coverage"] or fan["outside_coverage"] else None
        reason = "central ray or fan leaves the prepared coverage" if status else None
        if status is None:
            status = "clear_central_ray" if central["passed"] else "obstructed_central_ray"
        return {
            "view": view,
            "shift": None if shift is None else asdict(shift),
            "status": status,
            **({} if reason is None else {"reason": reason}),
            "probe": probe.to_dict(),
            "pose_mm": {
                "origin": pose.origin_mm.tolist(),
                "contact": pose.contact_mm.tolist(),
                "target": pose.target_mm.tolist(),
                "axis": pose.axis.tolist(),
                "lateral": pose.lateral.tolist(),
            },
            "inward_mm": inward,
            "sector_deg": self.sector_deg,
            "depth_mm": self.depth(view),
            "central_ray_at_contact": central,
            **({} if face_contact is None else {"face_contact": face_contact}),
            "fan": fan,
            "apex_offplane_mm": float(abs(rel @ pose.elevation)),
            "apex_depth_mm": float(depth),
            "apex_in_sector": self.apex_in_sector(view, pose),
            "apex_in_sector_every_frame": self.apex_in_sector_every_frame(view, pose),
        }

    def sample(self, views, levels, *, per_cell=1, kinds=SHIFTS, seed=20261104, nominal=None):
        """Nominal plus perturbed poses for every (view, level, kind) cell."""
        rng = np.random.default_rng(seed)
        nominal = {} if nominal is None else dict(nominal)
        records = []
        for view in views:
            if view not in nominal:
                nominal[view] = self.nominal(view)
            base = self.describe(view, nominal[view])
            base["id"] = f"{view}-nominal"
            window = self.contact_candidates.get("A4C" if view in APICAL else view)
            if window is not None:
                base["contact_window_selection"] = window
            records.append(base)
            for level in levels:
                for kind in kinds:
                    for k in range(per_cell):
                        shift = self.draw_shift(kind, level, rng)
                        pose = self.shifted(view, nominal[view], shift)
                        if pose is None:
                            records.append(
                                {
                                    "id": f"{view}-{level}-{kind}-{k}",
                                    "view": view,
                                    "shift": asdict(shift),
                                    "status": "rejected",
                                    "reason": "slid contact finds no skin entry in coverage",
                                }
                            )
                            continue
                        record = self.describe(view, pose, shift)
                        record["id"] = f"{view}-{level}-{kind}-{k}"
                        records.append(record)
        return records


# -- request writing --------------------------------------------------------------------
def write_render_plan(records, output, *, reference_request, reference_protocol, model, time_s):
    """One single-frame request per pose, inheriting the acquisition contract.

    The reference protocol supplies every acquisition/display setting including the
    shared exposure reference; only probe, frame count and start clock change.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    base = json.loads(Path(reference_request).read_text())
    protocol = json.loads(Path(reference_protocol).read_text())
    if Path(base["source"]["anatomy"]).resolve() != Path(model.path).resolve():
        raise ValueError("Reference request pins another anatomical model")
    if len(base["jobs"]) != 1 or base["jobs"][0]["modality"] != "us":
        raise ValueError("Reference request must hold exactly one US job")
    job_template = base["jobs"][0]
    plan = []
    for record in records:
        if record["status"] == "rejected":
            continue
        folder = output / record["id"]
        folder.mkdir()
        doc = copy.deepcopy(protocol)
        doc.update(probe=record["probe"], frames=1, start_time_s=time_s)
        doc["depth_m"] = record["depth_mm"] / 1000.0  # per-view imaging depth
        (folder / "protocol.json").write_text(json.dumps(doc, indent=2) + "\n")
        request = copy.deepcopy(base)
        request["name"] = "us-pose-sample-" + record["id"]
        job = copy.deepcopy(job_template)
        job.update(id="us-" + record["id"], protocol=str(folder / "protocol.json"))
        job["output"] = {"previews": True}
        request["jobs"] = [job]
        request["output"] = {"directory": str(folder / "run")}
        (folder / "request.json").write_text(json.dumps(request, indent=2) + "\n")
        plan.append({"id": record["id"], "request": str(folder / "request.json"), "job": job["id"]})
    (output / "render-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def compare_reference(records, reference_probe, *, view="A4C"):
    """Distance and angles between the nominal pose of ``view`` and a probe."""
    if reference_probe is None:
        return None
    nominal = next((r for r in records if r["id"] == f"{view}-nominal"), None)
    if nominal is None or "probe" not in nominal:
        return None
    probe = nominal["probe"]

    def angle(a, b):
        return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))

    return {
        "view": view,
        "origin_distance_mm": float(
            np.linalg.norm(np.subtract(probe["origin_m"], reference_probe["origin_m"])) * 1e3
        ),
        "axis_angle_deg": angle(probe["axis"], reference_probe["axis"]),
        "lateral_angle_deg": angle(probe["lateral_axis"], reference_probe["lateral_axis"]),
        "scope": "Nominal sampler pose versus the accepted saved probe; not an acceptance gate.",
    }


def sample_to_manifest(
    model,
    source_frame,
    output,
    *,
    views=VIEWS,
    levels=LEVEL_ORDER,
    kinds=SHIFTS,
    per_cell=1,
    seed=20261104,
    reference_request=None,
    reference_protocol=None,
):
    """Sample, audit and record poses; optionally write single-frame render requests."""
    output = Path(output)
    arrays = load_source_frame(model, source_frame)
    sampler = PoseSampler(model, arrays)
    records = sampler.sample(views, levels, per_cell=per_cell, kinds=kinds, seed=seed)
    manifest = {
        "schema": 1,
        "kind": "us-pose-samples",
        "anatomy_identity": model.identity,
        "position": sampler.position.value,
        "source_frame": model.document["source_frame"],
        "landmarks_mm": sampler.marks.to_dict(),
        "levels": {k: asdict(v) for k, v in LEVELS.items()},
        "shift_kinds": list(kinds),
        "seed": seed,
        "sector_deg": sampler.sector_deg,
        "depth_mm": dict(sampler.depth_mm),
        "counts": {
            status: sum(r["status"] == status for r in records)
            for status in ("clear_central_ray", "obstructed_central_ray", "rejected")
        },
        "scope": "Probe handling on fixed prepared anatomy; sampled line audits are not "
        "acoustic aperture audits and poses carry no image-quality claim.",
        "poses": records,
    }
    if reference_request is not None:
        # The probe lives in the reference request's own job protocol.
        job = json.loads(Path(reference_request).read_text())["jobs"][0]
        reference_probe = json.loads(Path(job["protocol"]).read_text()).get("probe")
        manifest["reference_probe_comparison"] = compare_reference(records, reference_probe)
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if reference_request is not None:
        if reference_protocol is None:
            raise ValueError("A render plan needs the accepted reference protocol")
        write_render_plan(
            records,
            output / "render",
            reference_request=reference_request,
            reference_protocol=reference_protocol,
            model=model,
            time_s=float(model.document["time_s"]),
        )
    return manifest


def main(argv=None):
    import argparse

    from cardioforger.anatomy.model import default_model_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="prepared model JSON (default registry)")
    parser.add_argument("--source-frame", type=Path, help="pinned saved frame (located if omitted)")
    parser.add_argument("--views", nargs="+", default=list(VIEWS), choices=VIEWS)
    parser.add_argument("--levels", nargs="+", default=list(LEVEL_ORDER), choices=LEVEL_ORDER)
    parser.add_argument("--kinds", nargs="+", default=list(SHIFTS), choices=SHIFTS)
    parser.add_argument("--per-cell", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--reference-request", type=Path, help="single-view US request")
    parser.add_argument("--reference-protocol", type=Path, help="shared-exposure protocol")
    args = parser.parse_args(argv)
    model = AnatomicalModel.load(args.model or default_model_path())
    source = args.source_frame or find_source_frame(model)
    manifest = sample_to_manifest(
        model,
        source,
        args.output,
        views=args.views,
        levels=args.levels,
        kinds=args.kinds,
        per_cell=args.per_cell,
        seed=args.seed,
        reference_request=args.reference_request,
        reference_protocol=args.reference_protocol,
    )
    print(json.dumps(manifest["counts"]))
    print(args.output / "manifest.json")


if __name__ == "__main__":
    main()
