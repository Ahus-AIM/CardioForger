"""Echo-view probe planes found on the heart's own data and chest queries (pure numpy, no GPU).

A probe plane is a probe prescription: ``origin`` on the skin at the acoustic window, ``axis`` the
beam (depth) direction into the body, ``lateral`` the in-plane image axis (to the viewer's right),
``elevation = axis x lateral`` the plane normal. The image point of lateral position ``x`` and
depth ``z`` is ``origin + z * axis + x * lateral``; the fan is the set of points whose angle from
the
axis is at most half the sector angle and whose depth lies between ``depth_min`` and ``depth``.

The search reads the scene through a ``SceneQuery`` (``echo_view_heart``: the heart's native mesh
raster per frame and the scene's point query for the chest, never a painted volume); a part id maps
to a display class (``class_of``) and the classes to the display groups. The window search moves the
origin along the skin of the chest (a family of beams through the target point inside the plane) and
scores every candidate on the tissue classes (lung and bone along the fan, chambers cut, unknown
voxels).
"""

from dataclasses import dataclass

import numpy as np

OUTSIDE = np.iinfo(np.uint16).max

CHAMBERS = {"RV": 130, "LV": 131, "RA": 132, "LA": 133}
LEAFLETS = {"aortic": 2601, "mitral": 2602, "tricuspid": 2605, "pulmonary": 2606}
RV_MYOCARDIUM = 30
VENTRICULAR_WALL = (RV_MYOCARDIUM, 31)
ATRIAL_WALL = (32, 33)
STRANDS = (2501, 2603)
CHORDAE = 2604
HEART_WALL = VENTRICULAR_WALL + ATRIAL_WALL + STRANDS
THIN_IDS = (*STRANDS, CHORDAE)
MUSCLE_AND_VALVES = (*VENTRICULAR_WALL, *ATRIAL_WALL, 34, 35, 36, 37)
VALVE_HALF_WIDTH_M = 0.0015
SEARCH_PIXEL_M = 0.0015

# display groups: one color each, in legend order. Part ids map to display classes
# (``class_of``) and the classes to these groups (``GROUP_OF_CLASS``): the one place that decides
# what a movie shows in which color.
GROUP_COLOURS = {
    "blood": "#ee1c25",
    "myocardium": "#7d1622",
    "valves": "#b8782f",
    "vessel wall, pericardium": "#7d3b7a",
    "pericardial fluid": "#8aa0bc",
    "fat": "#f0d048",
    "lung": "#454545",
    "bone, cartilage": "#ffffff",
    "liver": "#b3bb86",
    "other soft tissue": "#8c8579",
    "air, outside": "#000000",
}
GROUP_OF_CLASS = {
    "outside model": "air, outside",
    "air": "air, outside",
    "airway": "air, outside",
    "bowel gas": "air, outside",
    "LV cavity": "blood",
    "RV cavity": "blood",
    "LA cavity": "blood",
    "RA cavity": "blood",
    "blood in vessels": "blood",
    "ventricular myocardium": "myocardium",
    "atrial myocardium": "myocardium",
    "papillary muscle, trabeculae": "myocardium",
    "valve leaflet": "valves",
    "chordae": "valves",
    "valve annulus": "valves",
    "vessel wall": "vessel wall, pericardium",
    "pericardium": "vessel wall, pericardium",
    "pericardial fluid": "pericardial fluid",
    "mediastinum, connective": "other soft tissue",
    "epicardial fat": "fat",
    "chest fat": "fat",
    "lung": "lung",
    "bone": "bone, cartilage",
    "costal cartilage": "bone, cartilage",
    "liver": "liver",
    "chest wall muscle": "other soft tissue",
    "stomach, bowel": "other soft tissue",
    "other organ": "other soft tissue",
    "spinal canal, cord": "other soft tissue",
    "other tissue": "other soft tissue",
}
CLASS_COLOURS = {name: GROUP_COLOURS[group] for name, group in GROUP_OF_CLASS.items()}
CLASS_NAMES = list(CLASS_COLOURS)
CLASS_INDEX = {name: k for k, name in enumerate(CLASS_NAMES)}


class ViewRefused(ValueError):
    """A pose rule finds no admissible pose for a view on this heart (recorded, not a crash)."""


def class_of(pid, name, role):
    """Display class name of one part id."""
    if pid == 0 or pid == OUTSIDE:
        return "outside model"
    for chamber, cid in CHAMBERS.items():
        if pid == cid:
            return f"{chamber} cavity"
    if pid in LEAFLETS.values():
        return "valve leaflet"
    if pid == CHORDAE:
        return "chordae"
    if pid in (34, 35, 36, 37, 42):
        return "valve annulus"
    if pid in VENTRICULAR_WALL:
        return "ventricular myocardium"
    if pid in ATRIAL_WALL:
        return "atrial myocardium"
    if pid in STRANDS:
        return "papillary muscle, trabeculae"
    if name in ("scene:fitted_chest:Air", "scene:air") or pid in (3002, 2111):
        return "air"
    if name.endswith(":Trachea"):
        return "airway"
    if pid == 3406:
        return "bowel gas"
    if pid == 2001:
        return "epicardial fat"
    if pid == 2002:
        return "pericardial fluid"
    if pid == 2003:
        return "pericardium"
    if pid in (2004, 41, 2110) or name.endswith(":Mediastinum"):
        return "mediastinum, connective"
    role = role or ""
    if role in ("blood", "closure_unknown", "vessel_unknown") or pid in (38, 39):
        return "blood in vessels"
    if role == "vessel_wall":
        return "vessel wall"
    if role.startswith("lung"):
        return "lung"
    if role in ("bone", "bone_effective", "bone_cortex", "bone_marrow", "rib") or role.startswith(
        "marrow"
    ):
        return "bone"
    if role == "costal_cartilage":
        return "costal cartilage"
    if role == "muscle":
        return "chest wall muscle"
    if role == "fat":
        return "chest fat"
    if role == "liver":
        return "liver"
    if role == "gut_wall":
        return "stomach, bowel"
    if role in (
        "spleen",
        "kidney_effective",
        "kidney_cortex",
        "kidney_medulla",
        "pancreas",
        "adrenal",
        "fluid",
        "breast",
    ):
        return "other organ"
    if role in ("csf", "cord"):
        return "spinal canal, cord"
    if role == "air":
        return "air"
    if role == "skin":
        return "chest fat"
    return "other tissue"


def class_table(parts):
    """``(lut, names)``: uint8 lookup of every uint16 part id to a class index, from the ``parts``
    table of the volume metadata ({id: {name, role}})."""
    lut = np.full(65536, CLASS_INDEX["other tissue"], np.uint8)
    lut[0] = lut[OUTSIDE] = CLASS_INDEX["outside model"]
    for pid, row in parts.items():
        lut[int(pid)] = CLASS_INDEX[class_of(int(pid), row["name"], row["role"])]
    return lut


# ------------------------------------------------------------------------------------ vectors
def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("zero vector")
    return v / n


def rotate(v, axis, degrees):
    """``v`` turned by ``degrees`` about the unit ``axis`` (Rodrigues)."""
    a = np.deg2rad(degrees)
    axis = unit(axis)
    v = np.asarray(v, float)
    return v * np.cos(a) + np.cross(axis, v) * np.sin(a) + axis * (v @ axis) * (1 - np.cos(a))


def in_plane(v, normal):
    """The unit vector of ``v`` projected into the plane of ``normal``."""
    normal = unit(normal)
    return unit(np.asarray(v, float) - (np.asarray(v, float) @ normal) * normal)


# -------------------------------------------------------------------------------------- probe
@dataclass
class Probe:
    """A probe-like plane. Lengths are metres in the scene frame."""

    origin: np.ndarray
    axis: np.ndarray
    lateral: np.ndarray
    depth_m: float
    sector_deg: float
    depth_min_m: float = 0.0

    @property
    def elevation(self):
        return np.cross(self.axis, self.lateral)

    def point(self, x, z, e=0.0):
        """World points of lateral ``x``, depth ``z`` (and elevation ``e``) arrays (metres)."""
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        out = (
            self.origin
            + z[..., None] * self.axis
            + x[..., None] * self.lateral
            + np.asarray(e, float)[..., None] * self.elevation
        )
        return out

    def coordinates(self, points):
        """Project world points into lateral, depth and elevation coordinates."""
        rel = np.asarray(points) - self.origin
        return np.stack([rel @ self.lateral, rel @ self.axis, rel @ self.elevation], -1)

    def fan_mask(self, x, z):
        half = np.deg2rad(self.sector_deg / 2)
        r = np.hypot(x, z)
        angle = np.abs(np.arctan2(x, z))
        return (r <= self.depth_m) & (r >= self.depth_min_m) & (angle <= half)

    def geometry(self):
        """Full precision in scene metres for pose and slab cache keys."""
        return dict(
            origin=self.origin.tolist(),
            axis=self.axis.tolist(),
            lateral=self.lateral.tolist(),
            depth_m=self.depth_m,
            sector_deg=self.sector_deg,
            depth_min_m=self.depth_min_m,
        )

    def to_dict(self, to_patient=None):
        """The prescription in millimetres (scene frame); ``to_patient`` maps scene vectors to
        patient (left, anterior, cranial) components."""
        d = {
            "origin_mm": (1000 * np.asarray(self.origin)).round(2).tolist(),
            "axis": np.asarray(self.axis).round(5).tolist(),
            "lateral": np.asarray(self.lateral).round(5).tolist(),
            "elevation": np.asarray(self.elevation).round(5).tolist(),
            "depth_mm": round(1000 * self.depth_m, 1),
            "depth_min_mm": round(1000 * self.depth_min_m, 1),
            "sector_deg": self.sector_deg,
        }
        if to_patient is not None:
            d["axis_lac"] = (to_patient @ self.axis).round(4).tolist()
            d["lateral_lac"] = (to_patient @ self.lateral).round(4).tolist()
        return d


def probe_from(origin, axis, normal, depth_m, sector_deg, depth_min_m=0.0, right_of_screen=None):
    """Probe with the beam ``axis``, the plane ``normal`` and the lateral axis ``normal x axis``
    (unit); ``right_of_screen`` is a vector that must have a positive lateral component (the lateral
    axis is flipped otherwise)."""
    axis = unit(axis)
    lateral = unit(np.cross(normal, axis))
    if right_of_screen is not None and lateral @ np.asarray(right_of_screen, float) < 0:
        lateral = -lateral
    return Probe(np.asarray(origin, float), axis, lateral, depth_m, sector_deg, depth_min_m)


@dataclass
class Landmarks:
    """Scene-frame landmarks in metres, from the volume (cycle means over the phases for the valves
    and chamber centers, end diastole for the axes)."""

    left: np.ndarray  # unit patient left, anterior, cranial in scene coordinates
    anterior: np.ndarray
    cranial: np.ndarray
    lv: np.ndarray
    rv: np.ndarray
    la: np.ndarray
    ra: np.ndarray
    mitral: np.ndarray
    tricuspid: np.ndarray
    aortic: np.ndarray
    pulmonary: np.ndarray
    apex: np.ndarray
    long_axis: np.ndarray  # unit, base to apex
    root_axis: np.ndarray  # unit, aortic valve to ascending aorta
    rv_apex: np.ndarray
    sternum_left_m: float
    ed: int
    es: int
    lv_volume_ml: np.ndarray

    @property
    def to_patient(self):
        return np.stack([self.left, self.anterior, self.cranial])

    def to_dict(self):
        d = {}
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                d[k] = (
                    (
                        1000 * v
                        if v.shape == (3,)
                        and k not in ("left", "anterior", "cranial", "long_axis", "root_axis")
                        else v
                    )
                    .round(4)
                    .tolist()
                )
            else:
                d[k] = v
        return d


def _centroid(points):
    return points.mean(0)


def find_landmarks(vol):
    """Landmarks of a heart volume (see ``Landmarks``)."""
    spacing = vol.spacing
    lv_vol = np.array([vol.count(t, CHAMBERS["LV"]) for t in range(vol.phases)]) * spacing**3 * 1e6
    ed, es = int(np.argmax(lv_vol)), int(np.argmin(lv_vol))

    def mean_over_phases(ids):
        out = []
        for t in range(vol.phases):
            p = vol.voxel_points(t, ids)
            if len(p):
                out.append(_centroid(p))
        if not out:
            raise ValueError(f"no voxels of part {ids}")
        return np.mean(out, 0)

    lv, rv, la, ra = (mean_over_phases(CHAMBERS[k]) for k in ("LV", "RV", "LA", "RA"))
    mitral, tricuspid = (mean_over_phases(LEAFLETS[k]) for k in ("mitral", "tricuspid"))
    aortic, pulmonary = (mean_over_phases(LEAFLETS[k]) for k in ("aortic", "pulmonary"))

    # patient axes from the chest classes (the scene's chest on a lattice about the heart): left
    # from the lungs, anterior from the spine to the sternum, cranial = anterior x left
    lung_l = vol.chest_part(lambda n: "lung" in n and n.endswith(" L"))
    lung_r = vol.chest_part(lambda n: "lung" in n and n.endswith(" R"))
    sternum = vol.chest_part(lambda n: n.endswith(":Sternum"))
    spine = vol.chest_part(lambda n: ":Vertebra" in n)
    if not (lung_l and lung_r and sternum and spine):
        raise ValueError("left or right lung, sternum or spine missing from the chest lattice")
    left_raw = lung_l[0] - lung_r[0]
    ant_raw = sternum[0] - spine[0]
    left = unit(left_raw)
    anterior = in_plane(ant_raw, left)
    cranial = unit(np.cross(anterior, left))
    liver = vol.chest_part(lambda n: n.endswith(":Liver"))
    if liver is not None and (lv - liver[0]) @ cranial < 0:
        raise ValueError("patient frame is mirrored: the liver lies cranial to the heart")
    sternum_left = float(sternum[0] @ left)

    # long axis: mitral center to the LV lumen voxel farthest from it at end diastole
    lv_pts = vol.voxel_points(ed, CHAMBERS["LV"])
    d = np.linalg.norm(lv_pts - mitral, axis=1)
    far = lv_pts[d >= np.percentile(d, 99.7)]
    apex = _centroid(far)
    long_axis = unit(apex - mitral)

    # root axis: line through the centers of 10 mm slabs of the aortic tube (wall label 40, the
    # fitted aorta wall and the left-circuit tube blood) distal of the aortic valve, within 22 mm of
    # the running axis (so that pulmonary veins and the atrium do not pull it)
    tube = vol.voxel_points(ed, (40, 3003, 2830))
    d = unit(aortic - lv)
    for _ in range(3):
        rel = tube - aortic
        along = rel @ d
        radial = np.linalg.norm(rel - along[:, None] * d, axis=1)
        keep = (along > 0.0) & (along < 0.035) & (radial < 0.022)
        if keep.sum() < 200:
            raise ValueError("too little aortic tube distal of the aortic valve")
        slabs = np.floor(along[keep] / 0.010).astype(int)
        centres = np.array([tube[keep][slabs == k].mean(0) for k in np.unique(slabs)])
        if len(centres) < 3:
            raise ValueError("aortic tube spans fewer than three slabs")
        line = np.linalg.svd(centres - centres.mean(0), full_matrices=False)[2][0]
        d = unit(line * np.sign(line @ d))
    root = d

    # RV apex: RV lumen voxel farthest from the tricuspid center
    rv_pts = vol.voxel_points(ed, CHAMBERS["RV"])
    d = np.linalg.norm(rv_pts - tricuspid, axis=1)
    rv_apex = _centroid(rv_pts[d >= np.percentile(d, 99.5)])
    return Landmarks(
        left,
        anterior,
        cranial,
        lv,
        rv,
        la,
        ra,
        mitral,
        tricuspid,
        aortic,
        pulmonary,
        apex,
        long_axis,
        root,
        rv_apex,
        sternum_left,
        ed,
        es,
        lv_vol,
    )


# ----------------------------------------------------------------------------- fan evaluation
LUNG = CLASS_INDEX["lung"]
BONE = CLASS_INDEX["bone"]
GAS = CLASS_INDEX["bowel gas"]
LIVER = CLASS_INDEX["liver"]
AIR = CLASS_INDEX["air"]
UNKNOWN = CLASS_INDEX["outside model"]
HEART_CLASSES = [
    CLASS_INDEX[n]
    for n in (
        "LV cavity",
        "RV cavity",
        "LA cavity",
        "RA cavity",
        "ventricular myocardium",
        "atrial myocardium",
    )
]
CHAMBER_CLASSES = {c: CLASS_INDEX[f"{c} cavity"] for c in CHAMBERS}


def skin_exit(vol, phase, start, direction, step=0.0005, max_m=0.30):
    """Skin point where the ray ``start + t * direction`` (``start`` inside the body) leaves the
    body: the first air sample of at least 8 mm of air. ``None`` when the ray ends before that or
    meets an unknown voxel first."""
    direction = unit(direction)
    ts = np.arange(0.0, max_m, step)
    pts = start + ts[:, None] * direction
    cls = vol.classes(phase, pts)
    n_air = int(0.008 / step)
    is_air = cls == AIR
    run = np.convolve(is_air.astype(int), np.ones(n_air, int), "valid") == n_air
    first_air = np.argmax(run) if run.any() else None
    if first_air is None:
        return None
    # unknown voxels before the air make the exit unusable
    if (cls[: first_air + n_air] == UNKNOWN).any():
        return None
    return pts[first_air]  # first air sample: the probe face touches the skin here


def fan_metrics(vol, phase, probe, rays=11, step=0.0005):
    """Tissue classes met along the fan of ``probe`` at ``phase`` (rays in the image plane):
    lung, bone and gas path (mm) before the first heart voxel, the heart-reaching fraction, the
    unknown
    fraction, and the central-ray liver path before the heart."""
    half = probe.sector_deg / 2
    angles = np.linspace(-half, half, rays)
    ts = np.arange(0.0, probe.depth_m, step)
    lung, bone, gas, liver, reach, unknown, heart_depth = [], [], [], [], [], [], []
    for a in angles:
        direction = rotate(probe.axis, probe.elevation, a)  # rotation within the image plane
        pts = probe.origin + ts[:, None] * direction
        cls = vol.classes(phase, pts)
        heart = np.isin(cls, HEART_CLASSES)
        first = int(np.argmax(heart)) if heart.any() else len(ts)
        before = np.arange(len(ts)) < first
        # the first sample inside the body (skin): path starts there
        lung.append(float(((cls == LUNG) & before).sum() * step * 1000))
        bone.append(float(((cls == BONE) & before).sum() * step * 1000))
        gas.append(float(((cls == GAS) & before).sum() * step * 1000))
        liver.append(float(((cls == LIVER) & before).sum() * step * 1000))
        reach.append(bool(heart.any()))
        heart_depth.append(float(first * step * 1000) if heart.any() else None)
        unknown.append(bool(((cls == UNKNOWN) & before).any()))
    centre = rays // 2
    reach = np.array(reach)
    used = reach if reach.any() else np.ones_like(reach)

    def mean(values):
        return float(np.asarray(values)[used].mean())

    return {
        "lung_mm_mean": mean(lung),
        "bone_mm_mean": mean(bone),
        "gas_mm_mean": mean(gas),
        "lung_mm_central": lung[centre],
        "bone_mm_central": bone[centre],
        "liver_mm_central": liver[centre],
        "skin_to_heart_mm_central": heart_depth[centre],
        "heart_reached_fraction": float(reach.mean()),
        "obstructed_fraction": mean(
            [(a + b + c) > 2.0 for a, b, c in zip(lung, bone, gas, strict=True)]
        ),
        "unknown_fraction": float(np.mean(unknown)),
    }


def plane_areas(vol, phase, probe, pixel=0.001, classes=None):
    """In-plane area (mm^2) of chamber lumens (and other classes) inside the fan at ``phase``."""
    half_w = probe.depth_m * np.sin(np.deg2rad(min(probe.sector_deg / 2, 89)))
    x = np.arange(-half_w, half_w, pixel) + pixel / 2
    z = np.arange(0, probe.depth_m, pixel) + pixel / 2
    X, Z = np.meshgrid(x, z)
    inside = probe.fan_mask(X, Z)
    cls = vol.heart_classes(phase, probe.point(X, Z))
    out = {}
    for name, c in (classes or CHAMBER_CLASSES).items():
        out[name] = float(((cls == c) & inside).sum() * (pixel * 1000) ** 2)
    return out


def chamber_areas_all(vol, probe, phases=None, pixel=0.001):
    """Full-plane (no fan) chamber areas in mm^2 per phase: {chamber: [..]}."""
    big = Probe(probe.origin, probe.axis, probe.lateral, probe.depth_m, 179.0, 0.0)
    phases = range(vol.phases) if phases is None else phases
    rows = [plane_areas(vol, t, big, pixel) for t in phases]
    return {k: [r[k] for r in rows] for k in CHAMBER_CLASSES}


# ----------------------------------------------------------------------------------- the views
@dataclass(frozen=True)
class ViewSpec:
    """One echo view, everything about it that is data: ``family`` (apical, parasternal,
    subcostal: the acoustic window), ``rule`` (the plane rule of
    :func:`build_view`: apical, psax, plax, subcostal), ``fan`` (sector deg, depth start m, depth
    end m: the median fan of the real EchoXFlow clips of the class), ``zoom`` (the fan keeps the
    real size and is centered on the aortic valve, :func:`standard_fan`) and ``dataset_class``
    (scanner class index of native_class_map.json, EchoPrime class, nearest EchoFine fine class:
    the view asked of the simulation, not classifier output). ``aim`` names the landmark the
    central beam aims at (its target is the beam point nearest to it), the anchor of a pose between
    two views (:func:`pose_between`)."""

    name: str
    title: str
    family: str
    rule: str
    fan: tuple
    dataset_class: tuple
    zoom: bool = False
    aim: str = "lv"
    lv_fraction: float | None = None


VIEW_TABLE = (
    ViewSpec("subcostal", "Subcostal four-chamber (through the liver)", "subcostal", "subcostal",
             (80.0, 0.0, 0.220), (8, "Subcostal", "subcostal_heart")),
    ViewSpec("subcostal_b", "Subcostal four-chamber (through the liver), window further left",
             "subcostal", "subcostal", (80.0, 0.0, 0.220), (8, "Subcostal", "subcostal_heart")),
    ViewSpec("a2c", "Apical two-chamber", "apical", "apical", (80.0, 0.0, 0.155),
             (0, "A2C", "a2ch_full"), aim="mitral"),
    ViewSpec("a3c", "Apical three-chamber", "apical", "apical", (80.0, 0.0, 0.155),
             (3, "A3C", "a3ch_full"), aim="mitral"),
    ViewSpec("a4c_rv", "Apical four-chamber, RV-focused", "apical", "apical", (45.0, 0.0, 0.150),
             (4, "A4C", "a4ch_rv"), aim="mitral"),
    ViewSpec("a4c_lv", "Apical four-chamber, LV-focused", "apical", "apical", (80.0, 0.0, 0.140),
             (1, "A4C", "a4ch_lv"), aim="mitral"),
    ViewSpec("a4c", "Apical four-chamber", "apical", "apical", (80.0, 0.0, 0.155),
             (1, "A4C", "a4ch_full"), aim="mitral"),
    ViewSpec("a5c", "Apical five-chamber", "apical", "apical", (80.0, 0.0, 0.150),
             (2, "A5C", "a5ch_full"), aim="mitral"),
    ViewSpec("psax_mv", "Parasternal short axis, mitral valve level", "parasternal", "psax",
             (80.0, 0.0, 0.150), (6, "Parasternal_Short", "psax_lv_base"), aim="mitral"),
    ViewSpec("psax_av", "Parasternal short axis, aortic valve level", "parasternal", "psax",
             (46.0, 0.045, 0.128), (7, "Parasternal_Short", "psax_av"), zoom=True, aim="aortic"),
    ViewSpec("psax_high", "Parasternal short axis, mid-ventricular (papillary) level",
             "parasternal", "psax", (80.0, 0.0, 0.160),
             (7, "Parasternal_Short", "psax_lv_mid"), lv_fraction=0.6),
    ViewSpec("psax_apex", "Parasternal short axis, apical level", "parasternal", "psax",
             (80.0, 0.0, 0.160), (7, "Parasternal_Short", "psax_lv_apex"), lv_fraction=0.8),
    ViewSpec("plax", "Parasternal long axis", "parasternal", "plax", (80.0, 0.0, 0.145),
             (5, "Parasternal_Long", "plax_full_lv")),
    ViewSpec("plax_av", "Parasternal long axis, zoom on the aortic valve", "parasternal", "plax",
             (49.0, 0.049, 0.120), (5, "Parasternal_Long", "plax_valves_av"), zoom=True,
             aim="aortic"),
)  # fmt: skip
"""The views in render order; every consumer reads its view data here."""
VIEW_SPEC = {v.name: v for v in VIEW_TABLE}
# Keep the standard exam stable. The drift cohort requests the extra apical level.
VIEWS = tuple(name for name in VIEW_SPEC if name != "psax_apex")
VIEW_TITLES = {v.name: v.title for v in VIEW_TABLE}
APICAL = tuple(v.name for v in VIEW_TABLE if v.rule == "apical")
PSAX = tuple(v.name for v in VIEW_TABLE if v.rule == "psax")
PSAX_ROTATION_DEG = 90.0  # clockwise about the PLAX beam axis, seen from the probe
PSAX_AV_TILT_LIMIT_DEG = 30.0  # a larger beam tilt to reach the aortic valve is flagged


def coverage_points(vol, probe, class_ids, phases, pixel=0.001, within=None):
    """(x, z) of the pixels of the plane of ``probe`` (no fan) whose class is in ``class_ids`` over
    ``phases`` (``within`` = optional (center, radius_m) restriction in the scene frame; the scene
    is asked only inside it)."""
    depth = 0.30
    x = np.arange(-depth, depth, pixel) + pixel / 2
    z = np.arange(0, depth, pixel) + pixel / 2
    X, Z = np.meshgrid(x, z)
    pts = probe.point(X, Z)
    keep = np.ones(X.shape, bool)
    if within is not None:
        keep = np.linalg.norm(pts - within[0], axis=-1) < within[1]
    out = []
    for t in phases:
        cls = np.full(X.shape, -1, int)
        classify = vol.heart_classes if set(class_ids) <= set(HEART_CLASSES) else vol.classes
        cls[keep] = classify(t, pts[keep])
        m = np.isin(cls, class_ids)
        out.append(np.stack([X[m], Z[m]], -1))
    return np.concatenate(out) if out else np.zeros((0, 2))


MAX_VIEW_DEPTH_M = 0.22
STANDARD_FAN = {v.name: v.fan for v in VIEW_TABLE}
"""Standard fan per view (``ViewSpec.fan``); the fan is set to it exactly, the anatomy outside is
cropped (the pose aims at the class's target structure)."""


ZOOM_BOX_AV_POSITION = 0.5
"""Where the aortic valve centre sits in the depth window of the zoomed aortic views (fraction of
the window from its start): the middle, as a sonographer centres the target."""


def standard_fan(name, probe, info, target=None):
    """Set the fan of a found view to the standard sector, depth start and depth end of its type.
    The zoomed aortic views (``plax_av``, ``psax_av``) keep the real sector and depth span but the
    box is placed on ``target`` (the aortic valve center): the central beam is steered in the plane
    through it and the window is centered on it at ``ZOOM_BOX_AV_POSITION``."""
    if name not in STANDARD_FAN:
        return
    sector, start, end = STANDARD_FAN[name]
    info["fitted_fan"] = {
        "sector_deg": round(probe.sector_deg, 1),
        "depth_min_mm": round(1000 * probe.depth_min_m, 1),
        "depth_mm": round(1000 * probe.depth_m, 1),
    }
    if VIEW_SPEC[name].zoom and target is not None:
        rel = np.asarray(target, float) - probe.origin
        e = probe.elevation
        in_plane_rel = rel - (rel @ e) * e
        distance = float(np.linalg.norm(in_plane_rel))
        aim = in_plane_rel / distance
        angle = float(np.degrees(np.arccos(np.clip(probe.axis @ aim, -1, 1))))
        sign = (
            1.0
            if rotate(probe.axis, e, angle) @ aim >= rotate(probe.axis, e, -angle) @ aim
            else -1.0
        )
        info["zoom_box"] = {
            "steered_deg": round(sign * angle, 2),
            "target_out_of_plane_mm": round(1000 * float(rel @ e), 1),
            "target_distance_mm": round(1000 * distance, 1),
            "target_position_in_window": ZOOM_BOX_AV_POSITION,
        }
        probe.axis = unit(rotate(probe.axis, e, sign * angle))
        probe.lateral = unit(rotate(probe.lateral, e, sign * angle))
        span = end - start
        # to 0.1 mm, the precision of views.json: every later reader then builds the same image grid
        start = round(max(0.0, distance - ZOOM_BOX_AV_POSITION * span), 4)
        end = round(start + span, 4)
    probe.sector_deg, probe.depth_min_m, probe.depth_m = sector, start, end


"""The deepest fan any view takes: the fast B-mode adapter's PSF kernel bank ends at 22 cm
(``echo_view_bmode``), so a deeper fan would only carry the constant noise floor. Shared by the pose
rule (``fit_fan``) and the adapter (``DepthBeyondBank``)."""


def fit_fan(
    points_xz,
    margin_deg=5.0,
    margin_m=0.012,
    min_sector=35.0,
    max_sector=100.0,
    max_depth=MAX_VIEW_DEPTH_M,
):
    """``(sector_deg, depth_m, depth_min_m)`` of the fan that holds all of ``points_xz``; the depth
    is clamped to ``max_depth`` (structures beyond it fall outside the view)."""
    angle = np.degrees(np.arctan2(np.abs(points_xz[:, 0]), points_xz[:, 1]))
    r = np.hypot(points_xz[:, 0], points_xz[:, 1])
    sector = float(np.clip(2 * (np.percentile(angle, 99.9) + margin_deg), min_sector, max_sector))
    depth = min(float(np.ceil((r.max() + margin_m) / 0.01) * 0.01), max_depth)
    depth_min = max(0.0, float(np.floor((r.min() - margin_m) / 0.01) * 0.01))
    return sector, depth, depth_min


PLAX_PRESS_M = 0.020
"""How far the parasternal probe is pressed into the intercostal space: the PLAX fan's apex lies
this far along the beam from the skin contact point, so the lead-in to the heart is 20 mm shorter
(the PSAX views and the aortic zoom take the pose of the pressed probe). The pressed-in 20 mm are
not imaged; the window search ranks the candidates by the fan from the pressed apex."""
PRESS_MIN_LEAD_M = 0.010
"""A pressed probe must stay at least this far outside the heart along the central beam."""


@dataclass
class Candidate:
    origin: np.ndarray
    beam: np.ndarray
    normal: np.ndarray
    target: np.ndarray
    angle_deg: float
    metrics: dict
    cost: float
    extra: dict


SHADOW_COST_PER_MM = 2.0  # bone and bowel gas along the fan, per mm (lung: 1 per mm)
MISSED_COST = 100.0  # per fraction of the fan's rays that miss the heart or meet unknown voxels


def obstruction_cost(m, central_lung=False):
    """The cost every window search shares, from :func:`fan_metrics` ``m``: the mean lung path
    (plus the central ray's with ``central_lung``) and the bone and gas paths at
    :data:`SHADOW_COST_PER_MM`, in millimetres; each search adds its own terms after it."""
    cost = m["lung_mm_mean"]
    if central_lung:
        cost = cost + m["lung_mm_central"]
    return cost + SHADOW_COST_PER_MM * m["bone_mm_mean"] + SHADOW_COST_PER_MM * m["gas_mm_mean"]


def window_search(
    vol,
    phase,
    target,
    normal,
    nominal,
    cone_deg,
    accept,
    step_deg=2.0,
    sector_deg=70.0,
    beyond_m=0.12,
    penalty_deg=0.05,
    press_m=0.0,
):
    """Candidate probe origins on the skin along beams through ``target`` inside the plane of
    ``normal``: beam directions ``nominal`` rotated about ``normal`` by up to ``cone_deg``. Returns
    the list of ``Candidate`` that pass ``accept(origin, beam)``, cheapest first. With ``press_m``
    the probe is pressed that far into the chest along the beam: the candidate's origin (the fan's
    apex) is ``press_m`` inside the skin contact point (kept in ``extra["skin_point"]``), and its
    metrics and cost are those of the pressed fan; a pressed origin that is not outside the heart
    by at least ``PRESS_MIN_LEAD_M`` is dropped."""
    out = []
    nominal = in_plane(nominal, normal)
    for phi in np.arange(-cone_deg, cone_deg + 1e-9, step_deg):
        beam = rotate(nominal, normal, phi)
        origin = skin_exit(vol, phase, target, -beam)
        if origin is None or not accept(origin, beam):
            continue
        extra = {}
        if press_m:
            skin_probe = Probe(origin, beam, unit(np.cross(normal, beam)), 0.30, sector_deg)
            extra = {
                "skin_point": origin,
                "skin_metrics": fan_metrics(vol, phase, skin_probe),
            }
            origin = origin + press_m * beam
        dist = float(np.linalg.norm(target - origin))
        probe = Probe(origin, beam, unit(np.cross(normal, beam)), dist + beyond_m, sector_deg)
        m = fan_metrics(vol, phase, probe)
        lead = m["skin_to_heart_mm_central"]
        if press_m and (lead is None or lead < 1000 * PRESS_MIN_LEAD_M):
            continue
        cost = (
            obstruction_cost(m)
            + MISSED_COST * (1 - m["heart_reached_fraction"])
            + MISSED_COST * m["unknown_fraction"]
            + penalty_deg * abs(phi)
        )
        out.append(Candidate(origin, beam, normal, target, float(phi), m, float(cost), extra))
    return sorted(out, key=lambda c: c.cost)


def _project(point, centre, normal):
    normal = unit(normal)
    return point - ((point - centre) @ normal) * normal


def build_view(name, vol, lm, recorded):
    """``(Probe, info)`` of echo view ``name`` for a heart; ``recorded`` is the cohort's
    {"a4c": {center_m, normal}, "a2c": {...}} planes of the MR cine stage (scene frame, metres).
    Raises ``ValueError`` when no admissible window exists (the view is then reported failed)."""
    ed = lm.ed
    left, ant, _cran = lm.left, lm.anterior, lm.cranial
    u = lm.long_axis  # base to apex
    lm.mitral + 0.5 * (lm.apex - lm.mitral)
    heart_c = np.mean([lm.lv, lm.rv, lm.la, lm.ra], 0)
    info = {"view": name, "title": VIEW_TITLES[name]}
    right_of = None
    coverage_ids = None
    within = None
    cone, step, sector0, beyond = 25.0, 2.0, 70.0, 0.12
    penalty = 0.05
    zoom = False
    extra = []
    press = 0.0

    def parasternal(origin, beam):
        off = origin @ left - lm.sternum_left_m
        return 0.005 <= off <= 0.090

    def apical(origin, beam):
        return origin @ left > heart_c @ left - 0.02

    accept = apical
    rule = VIEW_SPEC[name].rule
    if rule == "apical":
        return _apical(name, vol, lm, recorded)
    if rule == "psax":
        return _psax_from_plax(name, vol, lm, recorded)
    if rule == "plax":
        normal = unit(np.cross(u, lm.aortic - lm.mitral))
        target = _project(0.5 * (lm.mitral + lm.aortic), lm.mitral, normal)
        w = unit(np.cross(normal, u))
        nominal = w if w @ ant < 0 else -w  # posterior, perpendicular to the long axis
        right_of = -u
        accept = parasternal
        cone, sector0, step = 65.0, 75.0, 2.5
        coverage_ids = [
            CHAMBER_CLASSES["LV"],
            CHAMBER_CLASSES["LA"],
            CHAMBER_CLASSES["RV"],
            *list(AORTA_LUMEN_CLASSES),
        ]
        within = (lm.mitral + 0.5 * (lm.aortic - lm.mitral), 0.055)
        extra = [lm.aortic]
        if name == "plax_av":
            target = _project(lm.aortic, lm.mitral, normal)
            zoom = True
            coverage_ids = [*list(AORTA_LUMEN_CLASSES), CLASS_INDEX["valve leaflet"]]
            within = (lm.aortic, 0.032)
        info["plane"] = "plane through the LV long axis and the aortic valve centre"
        press = PLAX_PRESS_M
    elif rule == "subcostal":
        return _subcostal(vol, lm, info, name)
    else:
        raise ValueError(name)

    cands = window_search(
        vol, ed, target, normal, nominal, cone, accept, step, sector0, beyond, penalty, press
    )
    if not cands:
        raise ViewRefused(f"{name}: no skin window along the beam family passes the window rule")
    best = cands[0]
    if press:
        info["probe_pressed_in_mm"] = 1000 * press
        info["skin_point_mm"] = (1000 * best.extra["skin_point"]).round(1).tolist()
        info["skin_search_metrics"] = best.extra["skin_metrics"]
        angle = np.degrees(np.arccos(abs(float(best.beam @ u))))
        info["beam_to_lv_long_axis_deg"] = round(float(angle), 1)
    return _finish(
        name,
        vol,
        lm,
        best,
        normal,
        right_of,
        coverage_ids,
        within,
        sector0,
        zoom,
        info,
        len(cands),
        extra,
    )


AORTA_LUMEN_CLASSES = (CLASS_INDEX["blood in vessels"],)


def _finish(
    name,
    vol,
    lm,
    best,
    normal,
    right_of,
    coverage_ids,
    within,
    sector0,
    zoom,
    info,
    n_cands,
    extra=(),
):
    probe = probe_from(
        best.origin,
        best.beam,
        normal,
        float(np.linalg.norm(best.target - best.origin)) + 0.12,
        sector0,
        0.0,
        right_of,
    )
    pts = coverage_points(vol, probe, coverage_ids, range(vol.phases), within=within)
    if len(pts) < 50:
        raise ViewRefused(f"{name}: the plane cuts too little of the intended structures")
    if name in APICAL:  # the veins and appendages beyond the atria do not count
        base = float(np.linalg.norm(0.5 * (lm.mitral + lm.tricuspid) - best.origin))
        pts = pts[np.hypot(pts[:, 0], pts[:, 1]) <= base + 0.040]
        info["depth_limit_mm"] = round(1000 * (base + 0.040), 1)
    if (
        name == "plax"
    ):  # the heart fills the fan; far structures (descending aorta) are not required
        reach = float(np.linalg.norm(lm.mitral - best.origin)) + 0.040
        pts = pts[np.hypot(pts[:, 0], pts[:, 1]) <= reach]
        info["depth_limit_mm"] = round(1000 * reach, 1)
    for q in extra:
        rel = q - probe.origin
        pts = np.vstack([pts, [[rel @ probe.lateral, rel @ probe.axis]]])
    sector, depth, depth_min = fit_fan(
        pts, margin_m=0.010, min_sector=35.0 if zoom else 45.0, max_sector=90.0
    )
    if zoom:
        sector = min(sector, 50.0)
    crop = zoom or info.get("crop_near_field", False)
    probe.sector_deg, probe.depth_m, probe.depth_min_m = sector, depth, depth_min if crop else 0.0
    info.update(
        window_angle_deg=best.angle_deg, window_candidates=n_cands, search_metrics=best.metrics
    )
    return probe, info


SUBCOSTAL_LIVER_MM = 20.0
SUBCOSTAL_LIVER_TARGET_MM = 60.0
SUBCOSTAL_PRESS_M = 0.070
"""How far the probe is pressed into the soft abdomen: the fan's apex lies this far along the beam
from the skin contact point."""


SUBCOSTAL_ROLL_MAX_DEG = 40.0
SUBCOSTAL_ROLL_COST_PER_DEG = 0.3
"""The subcostal plane holds the LV long axis and is the four-chamber plane rolled about it by at
most this much (cost per degree of roll)."""
SUBCOSTAL_B_LATERAL_M = 0.09
"""``subcostal_b`` also tries windows up to this far toward the patient's left of the xiphoid
(``subcostal`` stops 30 mm left of it)."""
SUBCOSTAL_B_DEPTH_MARGIN_M = 0.020
"""``subcostal_b`` keeps the crux at most this much deeper (from the skin) than the window of
``subcostal`` has it."""
SUBCOSTAL_B_COST_SLACK = 40.0
"""``subcostal_b`` takes, among the windows through the liver whose cost (after the liver credit) is
within this of the best, the one whose beam leaves the LV long axis most horizontal in the image."""


def lv_axis_angle_deg(lm, beam, normal, right_of):
    """Angle (degrees, 0 to 90) between the LV long axis (mitral center to apex) and the image
    horizontal of the plane of ``beam`` and ``normal`` (image lateral = ``normal x beam``), the axis
    taken as projected into the plane."""
    lateral = unit(np.cross(normal, beam))
    if lateral @ right_of < 0:
        lateral = -lateral
    axis = lm.apex - lm.mitral
    return float(np.degrees(np.arctan2(abs(axis @ beam), abs(axis @ lateral))))


def _subcostal(vol, lm, info, name="subcostal"):
    """Probe just below the xiphoid (or under the left costal margin), aimed at the crux of the
    heart (between the mitral and tricuspid centers); the plane holds the beam and the LV long axis
    (apex and mitral center: the LV is cut at its full length), the four-chamber plane rolled about
    that axis, so the four chambers lie across the fan with the liver on top.
    ``subcostal_b``: the same view from a window further toward the patient's left, chosen for the
    most horizontal LV long axis in the image (the beam rocked to enter more from below-right)."""
    ed = lm.ed
    variant_b = name == "subcostal_b"
    crux = 0.5 * (lm.mitral + lm.tricuspid)
    pts = vol.chest_part(lambda n: n.endswith(":Sternum"))[2]
    low = pts[(pts @ lm.cranial) < (pts @ lm.cranial).min() + 0.005].mean(0)  # xiphoid tip
    tried = 0
    candidates = []
    top = SUBCOSTAL_B_LATERAL_M if variant_b else 0.03
    # the plane holds the LV long axis (apex and mitral center): the four-chamber plane (it also
    # holds the tricuspid center) rolled about the long axis by up to SUBCOSTAL_ROLL_MAX_DEG; the
    # windows are the skin points where the beams through the crux (projected into the plane) that
    # lie in it leave the body below the xiphoid
    long_axis = unit(lm.apex - lm.mitral)
    four_chamber = unit(np.cross(lm.mitral - lm.tricuspid, lm.apex - lm.tricuspid))
    for roll in np.arange(-SUBCOSTAL_ROLL_MAX_DEG, SUBCOSTAL_ROLL_MAX_DEG + 1e-9, 5.0):
        plane_normal = unit(rotate(four_chamber, long_axis, roll))
        target = crux - ((crux - lm.mitral) @ plane_normal) * plane_normal
        base = in_plane(lm.cranial, plane_normal)
        for phi in np.arange(0.0, 360.0, 2.0):
            beam = rotate(base, plane_normal, phi)
            origin = skin_exit(vol, ed, target, -beam)
            if origin is None:
                continue
            rel = origin - low
            lateral, below = float(rel @ lm.left), float(-(rel @ lm.cranial))
            if not (-0.09 <= lateral <= top and 0.020 <= below <= 0.120):
                continue
            normal = plane_normal
            dist = float(np.linalg.norm(target - origin))
            probe = probe_from(origin, beam, normal, 0.30, 179.0, 0.0, lm.lv - lm.rv)
            fan = Probe(origin, beam, probe.lateral, dist + 0.10, 80.0)
            m = fan_metrics(vol, ed, fan)
            if m["skin_to_heart_mm_central"] is None:
                continue
            areas = plane_areas(vol, ed, probe)
            small = min(areas.values())
            if small < 150.0:
                continue
            tried += 1
            cost = obstruction_cost(m) + MISSED_COST * m["unknown_fraction"]
            cost += 0.7 * m["skin_to_heart_mm_central"] - 0.02 * min(small, 1500.0)
            cost += SUBCOSTAL_ROLL_COST_PER_DEG * abs(roll)
            candidates.append(
                (
                    Candidate(
                        origin,
                        beam,
                        normal,
                        target,
                        float(roll),
                        m,
                        float(cost),
                        {"crux_depth_m": dist, "lateral_m": lateral},
                    ),
                    normal,
                )
            )
    # the view is "through the liver": the beam's center line crosses at least SUBCOSTAL_LIVER_MM of
    # liver before the heart; a window without any such candidate is refused by name
    through = [c for c in candidates if c[0].metrics["liver_mm_central"] >= SUBCOSTAL_LIVER_MM]
    if not through:
        most = max((c[0].metrics["liver_mm_central"] for c in candidates), default=0.0)
        raise ViewRefused(
            f"subcostal: no window below the xiphoid reaches four chambers through at least "
            f"{SUBCOSTAL_LIVER_MM:.0f} mm of liver (most liver on a beam's centre line: "
            f"{most:.0f} mm of {len(candidates)} candidates)"
        )

    # a real subcostal beam crosses a long stretch of liver (50 to 100 mm): every mm of liver
    # on the center line up to SUBCOSTAL_LIVER_TARGET_MM pays back the cost of the longer path
    def cost(c):
        return c[0].cost - min(c[0].metrics["liver_mm_central"], SUBCOSTAL_LIVER_TARGET_MM)

    right_of = lm.lv - lm.rv
    best = min(through, key=cost)
    standard = min((c for c in through if c[0].extra["lateral_m"] <= 0.03), key=cost, default=best)
    info["crux_depth_mm_of_subcostal_window"] = round(1000 * standard[0].extra["crux_depth_m"], 1)
    if variant_b:
        # the heart must stay as near as the standard subcostal view has it (plus a margin), or
        # the whole view lies in the far field
        reach = standard[0].extra["crux_depth_m"] + SUBCOSTAL_B_DEPTH_MARGIN_M
        close = [c for c in through if c[0].extra["crux_depth_m"] <= reach] or through
        best = min(close, key=cost)
        near = [c for c in close if cost(c) <= cost(best) + SUBCOSTAL_B_COST_SLACK]
        best = min(near, key=lambda c: lv_axis_angle_deg(lm, c[0].beam, c[1], right_of))
    cand, normal = best
    info["crux_depth_mm_from_skin"] = round(1000 * cand.extra["crux_depth_m"], 1)
    info["lv_axis_to_horizontal_deg_at_skin_window"] = round(
        lv_axis_angle_deg(lm, cand.beam, normal, right_of), 1
    )
    info["liver_path_mm_central_at_skin"] = cand.metrics["liver_mm_central"]
    info["plane"] = "plane through the beam and the tricuspid-mitral line; window below the xiphoid"
    info["xiphoid_tip_mm"] = (1000 * low).round(1).tolist()
    # The probe is pressed into the soft upper abdomen: the fan's apex is SUBCOSTAL_PRESS_M along
    # the beam from the skin contact point (same direction, after the window search); the depth
    # is measured from the new apex, and the liver path from it.
    skin = cand.origin
    pressed = skin + SUBCOSTAL_PRESS_M * cand.beam
    dist = float(np.linalg.norm(cand.target - pressed))
    fan = Probe(pressed, cand.beam, probe_from(pressed, cand.beam, normal, 0.30, 179.0).lateral,
                dist + 0.10, 80.0)  # fmt: skip
    metrics = fan_metrics(vol, ed, fan)
    info["roll_about_lv_long_axis_from_four_chamber_deg"] = cand.angle_deg
    cand = Candidate(
        pressed, cand.beam, normal, cand.target, cand.angle_deg, metrics, cand.cost, {}
    )
    info["probe_pressed_in_mm"] = 1000 * SUBCOSTAL_PRESS_M
    info["skin_point_mm"] = (1000 * skin).round(1).tolist()
    info["liver_path_mm_central"] = metrics["liver_mm_central"]
    info["liver_rule_met_after_pressing"] = bool(metrics["liver_mm_central"] >= SUBCOSTAL_LIVER_MM)
    ids = list(CHAMBER_CLASSES.values())
    return _finish(name, vol, lm, cand, normal, right_of, ids, None, 85.0, False, info, tried)


# ------------------------------------------------------------------------------- apical views
ROOT_IDS = (40, 3003, LEAFLETS["aortic"], 2830)  # root and fitted walls, leaflet, blood
ROOT_RADIUS_M = 0.032
LVOT_RADIUS_M = 0.016
FAN_TIP_ABOVE_APEX_M = 0.015


def root_points(vol, lm):
    """Per phase the voxel centers of the aortic root (wall, leaflet, tube blood within 32 mm of
    the cycle-mean aortic valve center) and of the LV outflow (LV lumen within 16 mm of it). Kept
    on the scene query itself (per landmark valve center), so a process with several hearts never
    reads another heart's root."""
    cache = vol.__dict__.setdefault("_root_points_cache", {})
    key = tuple(np.asarray(lm.aortic, float).tolist())
    if key not in cache:
        rows = []
        for t in range(vol.phases):
            root = vol.voxel_points(t, ROOT_IDS)
            root = root[np.linalg.norm(root - lm.aortic, axis=1) < ROOT_RADIUS_M]
            lvot = vol.voxel_points(t, CHAMBERS["LV"])
            lvot = lvot[np.linalg.norm(lvot - lm.aortic, axis=1) < LVOT_RADIUS_M]
            rows.append(np.vstack([root, lvot]))
        cache[key] = rows
    return cache[key]


def root_in_plane(vol, lm, origin, normal, half=VALVE_HALF_WIDTH_M):
    """Aortic root / LVOT voxels within ``half`` of the plane, per phase."""
    return [int((abs((pts - origin) @ normal) < half).sum()) for pts in root_points(vol, lm)]


RV_LANDMARK_IN_PLANE_M = 0.008  # the mitral annulus center lies within twice this of the plane
RV_LV_RATIO_TARGET = 0.85  # the plausible RV basal width over the LV's (ASE: about 0.6 to 1)
RV_WIDTH_PLAUSIBLE_M = 0.042  # the RV basal width the plane stays at where it can
ROOT_SLIVER_VOXELS = 200  # aortic root or LVOT voxels the a4c_rv plane may graze per frame
RV_WIDTH_DEPTH_M = 0.20
RV_WIDTH_SECTOR_DEG = 120.0


def _basal_width(mask, pixel, base, tip, X, Z):
    """Widest transverse extent (m) of the largest part of ``mask`` (image pixels at ``X``, ``Z``)
    within the basal third of its length along the axis from the in-plane point ``base`` to ``tip``:
    the ASE basal diameter of a chamber. ``None`` for an empty mask."""
    from scipy import ndimage

    labelled, count = ndimage.label(mask)
    if count == 0:
        return None
    sizes = ndimage.sum(mask, labelled, range(1, count + 1))
    mask = labelled == (1 + int(np.argmax(sizes)))
    axis = np.asarray(tip, float) - np.asarray(base, float)
    if np.linalg.norm(axis) < 1e-6:
        return None
    axis = axis / np.linalg.norm(axis)
    side = np.array([-axis[1], axis[0]])
    x, z = X[mask], Z[mask]
    along = (x - base[0]) * axis[0] + (z - base[1]) * axis[1]
    across = (x - base[0]) * side[0] + (z - base[1]) * side[1]
    lo, hi = float(along.min()), float(along.max())
    basal = along <= lo + (hi - lo) / 3.0
    bins = np.floor((along[basal] - lo) / pixel).astype(int)
    widest = 0.0
    for k in np.unique(bins):
        sel = across[basal][bins == k]
        widest = max(widest, float(sel.max() - sel.min()) + pixel)
    return widest


def rv_basal_width(vol, lm, origin, beam, normal, phase=None):
    """``{rv_width_m, lv_width_m, ratio}`` of the plane at end diastole: the RV and the LV basal
    diameters (``_basal_width``: tricuspid annulus center to RV apex, mitral annulus center to LV
    apex, projected into the plane) of the cavities cut by it. ``None`` without RV or LV."""
    phase = lm.ed if phase is None else phase
    pixel = 0.001
    probe = probe_from(origin, beam, normal, RV_WIDTH_DEPTH_M, RV_WIDTH_SECTOR_DEG)
    half_w = probe.depth_m * np.sin(np.deg2rad(probe.sector_deg / 2))
    x = np.arange(-half_w, half_w, pixel) + pixel / 2
    z = np.arange(0, probe.depth_m, pixel) + pixel / 2
    X, Z = np.meshgrid(x, z)
    cls = vol.heart_classes(phase, probe.point(X, Z))

    def in_plane(point):
        d = np.asarray(point, float) - probe.origin
        return np.array([d @ probe.lateral, d @ probe.axis])

    widths = []
    for chamber, base, tip in (
        ("RV", lm.tricuspid, lm.rv_apex),
        ("LV", lm.mitral, lm.apex),
    ):
        mask = cls == CHAMBER_CLASSES[chamber]
        widths.append(_basal_width(mask, pixel, in_plane(base), in_plane(tip), X, Z))
    if widths[0] is None or widths[1] is None or widths[1] <= 0:
        return None
    return {"rv_width_m": widths[0], "lv_width_m": widths[1], "ratio": widths[0] / widths[1]}


def _areas(vol, origin, beam, normal, phases, pixel=0.002):
    probe = probe_from(origin, beam, normal, 0.30, 179.0)
    rows = [plane_areas(vol, t, probe, pixel) for t in phases]
    return {k: [r[k] for r in rows] for k in CHAMBER_CLASSES}


def _valves_cut(vol, origin, normal, half=VALVE_HALF_WIDTH_M):
    """Fraction of phases in which mitral and tricuspid leaflet voxels lie in the plane."""
    out = {}
    for name in ("mitral", "tricuspid"):
        hits = [
            len(p) and bool((abs((p - origin) @ normal) < half).any())
            for p in (vol.voxel_points(t, LEAFLETS[name]) for t in range(vol.phases))
        ]
        out[name] = float(np.mean(hits))
    return out


RV_AIM_TOWARD_SEPTUM = 0.4  # of the way from the RV cavity center to the LV cavity center
RV_CENTRE_SLAB_M = 0.004  # half thickness of the slab of the plane that holds the RV center
A2C_RV_MYOCARDIUM_TOLERANCE_PX = 30
"""RV myocardium (label 30, no cavity) that the tested fan of the A2C may hold per frame: a sliver
of septum at the edge of the fan is not an RV section; the RV cavity (label 130) stays excluded."""
A2C_DEPTH_BEYOND_BASE_M = (
    0.060  # depth of the tested fan beyond the valve plane: the view's own reach
)
A2C_FAN_SECTOR_DEG = 90.0  # guard sector for RV exclusion, wider than the exported fan
A2C_MIN_AREA_MM2 = 250.0
A2C_LA_MIN_FRACTION = 0.5
"""The A2C shows the left atrium: its section in every frame is at least this fraction of the A4C
plane's (rolls below it are used only when no roll reaches it)."""
A2C_ANGLE_FROM_A4C_DEG = 60.0  # ASE: the A2C is the A4C turned about 60 degrees about the long axis
A2C_CS_RADIUS_M = 0.006  # the plane cuts the coronary sinus when it passes this close to its groove
A2C_COARSE_DEG = 2.0
A2C_FINE_DEG = 0.25


def _a2c_frames(vol, lm, skin, beam, n0, rho, grid, depth_m):
    """Per-frame numbers of the plane at roll ``rho`` (degrees about the long axis from the A4C)."""
    X, Z, inside, pixel = grid
    normal = unit(rotate(n0, beam, rho))
    probe = probe_from(skin, beam, normal, depth_m, A2C_FAN_SECTOR_DEG)
    pts = probe.point(X[inside], Z[inside])
    area = pixel**2 * 1e6
    near_valve = np.linalg.norm(pts - lm.aortic, axis=1)
    rows = {
        "root_pixels": [],
        "rv_cavity_pixels": [],
        "rv_myocardium_pixels": [],
        "ra_cavity_pixels": [],
        "lv_mm2": [],
        "la_mm2": [],
        "mitral_in_plane": [],
        "cs_distance_mm": [],
    }
    for t in range(vol.phases):
        ids = vol.heart_ids(t, pts)
        rows["rv_cavity_pixels"].append(int((ids == CHAMBERS["RV"]).sum()))
        rows["rv_myocardium_pixels"].append(int((ids == RV_MYOCARDIUM).sum()))
        rows["ra_cavity_pixels"].append(int((ids == CHAMBERS["RA"]).sum()))
        root = np.isin(ids, ROOT_IDS) & (near_valve < ROOT_RADIUS_M)
        lvot = (ids == CHAMBERS["LV"]) & (near_valve < LVOT_RADIUS_M)
        rows["root_pixels"].append(int((root | lvot).sum()))
        rows["lv_mm2"].append(float((ids == CHAMBERS["LV"]).sum() * area))
        rows["la_mm2"].append(float((ids == CHAMBERS["LA"]).sum() * area))
        mit = vol.voxel_points(t, LEAFLETS["mitral"])
        rows["mitral_in_plane"].append(
            bool(len(mit) and (abs((mit - skin) @ normal) < VALVE_HALF_WIDTH_M).any())
        )
        ring = vol.voxel_points(t, (37,))
        if len(ring):
            groove = ring[np.argmin(ring @ lm.cranial)]  # the inferior-most point of the annulus
            rows["cs_distance_mm"].append(float(1000 * abs((groove - skin) @ normal)))
        else:
            rows["cs_distance_mm"].append(float("nan"))
    return normal, rows


def _a2c_excess(rows):
    """What a roll lacks of the admissible rule in its worst frame: RV cavity pixels and RV
    myocardium pixels beyond the tolerance, and root pixels (0 for an admissible roll)."""
    return (
        max(rows["rv_cavity_pixels"])
        + max(rows["ra_cavity_pixels"])
        + max(max(rows["rv_myocardium_pixels"]) - A2C_RV_MYOCARDIUM_TOLERANCE_PX, 0)
        + max(rows["root_pixels"])
    )


def _a2c_admissible(rows):
    return (
        max(rows["rv_cavity_pixels"]) == 0
        and max(rows["ra_cavity_pixels"]) == 0
        and max(rows["rv_myocardium_pixels"]) <= A2C_RV_MYOCARDIUM_TOLERANCE_PX
        and max(rows["root_pixels"]) == 0
        and min(rows["lv_mm2"]) >= A2C_MIN_AREA_MM2
        and min(rows["la_mm2"]) >= A2C_MIN_AREA_MM2
        and float(np.mean(rows["mitral_in_plane"])) >= 0.9
    )


def _a2c_key(rows):
    cut = float(np.mean(np.asarray(rows["cs_distance_mm"]) <= 1000 * A2C_CS_RADIUS_M))
    clean = max(rows["rv_myocardium_pixels"]) == 0  # a roll that needs no tolerance ranks first
    return (clean, cut >= 1.0, cut, float(np.mean(rows["lv_mm2"])))


def _a2c_side(beam, n0, skin, aortic):
    """+1 or -1: the sign of the roll about the long axis that turns the A4C plane away from the A3C
    plane (the plane through the apex, the long axis and the aortic valve center). The A3C lies
    about 60 degrees from the A4C on one side, the A2C 60 degrees on the other (ASE)."""
    nrm = unit(np.cross(beam, aortic - skin))
    a3c = float(np.degrees(np.arctan2(np.cross(n0, nrm) @ beam, n0 @ nrm)))
    a3c = (a3c + 90.0) % 180.0 - 90.0  # a plane has no sense: (-90, 90]
    return -1.0 if a3c > 0 else 1.0


def _a2c_roll(vol, lm, skin, beam, n0, base_m):
    """The A2C plane: the A4C probe origin and beam (LV apex to the mitral annulus center), plane
    rolled about the long axis to a roll with zero RV cavity and zero RA cavity in every frame and
    at most ``A2C_RV_MYOCARDIUM_TOLERANCE_PX`` pixels of RV myocardium (label 30) per frame, no
    LVOT or aortic root, LA and the mitral valve in plane. Among those the roll on the side away
    from the A3C plane whose angle from the A4C plane is nearest ``A2C_ANGLE_FROM_A4C_DEG`` (ASE: 60
    degrees), then the one that needs no myocardium tolerance, then the one that cuts the
    posterior-inferior annulus groove in every frame, then the largest mean LV section. No such
    roll: ValueError."""
    side = _a2c_side(beam, n0, skin, lm.aortic)
    pixel = SEARCH_PIXEL_M
    depth_m = base_m + A2C_DEPTH_BEYOND_BASE_M
    half = depth_m * np.sin(np.deg2rad(A2C_FAN_SECTOR_DEG / 2))
    xs = np.arange(-half, half, pixel) + pixel / 2
    zs = np.arange(0, depth_m, pixel) + pixel / 2
    X, Z = np.meshgrid(xs, zs)
    fan = Probe(skin, beam, np.zeros(3), depth_m, A2C_FAN_SECTOR_DEG).fan_mask(X, Z)
    grid = (X, Z, fan, pixel)
    scanned, best = {}, None
    la_a4c = _a2c_frames(vol, lm, skin, beam, n0, 0.0, grid, depth_m)[1]["la_mm2"]

    def consider(rho):
        nonlocal best
        rho = round(float(((rho + 180.0) % 360.0) - 180.0), 4)
        if rho in scanned:
            return
        normal, rows = _a2c_frames(vol, lm, skin, beam, n0, rho, grid, depth_m)
        scanned[rho] = rows
        if _a2c_admissible(rows):
            angle = (side * rho) % 180.0  # the plane's angle from the A4C on the A2C side
            key = _a2c_key(rows)
            la_fraction = min(a / max(b, 1.0) for a, b in zip(rows["la_mm2"], la_a4c, strict=True))
            rank = (
                la_fraction >= A2C_LA_MIN_FRACTION,
                -round(abs(angle - A2C_ANGLE_FROM_A4C_DEG), 4),
                key,
            )
            if best is None or rank > best[0]:
                best = (rank, key, rho, normal, rows)

    for rho in np.arange(-180.0, 180.0, A2C_COARSE_DEG):
        consider(rho)
    if (
        best is None
    ):  # the nearest misses, scanned finely: a plane can clear the RV between two rolls
        misses = sorted(scanned, key=lambda r: _a2c_excess(scanned[r]))
        for centre in misses[:2]:
            for rho in np.arange(
                centre - 3 * A2C_COARSE_DEG, centre + 3 * A2C_COARSE_DEG + 1e-9, A2C_FINE_DEG
            ):
                consider(rho)
    if best is None:
        rv_min = {r: _a2c_excess(v) for r, v in scanned.items()}
        least = min(rv_min, key=rv_min.get)
        raise ViewRefused(
            f"a2c: no roll about the long axis gives zero RV and RA cavity and at most "
            f"{A2C_RV_MYOCARDIUM_TOLERANCE_PX} RV myocardium pixels in every frame with LA, the "
            f"mitral valve and no aortic root in plane (fewest excess RV pixels "
            f"{rv_min[least]} at roll {least}: RV cavity "
            f"{max(scanned[least]['rv_cavity_pixels'])}, RV myocardium "
            f"{max(scanned[least]['rv_myocardium_pixels'])})"
        )
    centre = best[2]
    for rho in np.arange(centre - A2C_COARSE_DEG, centre + A2C_COARSE_DEG + 1e-9, A2C_FINE_DEG):
        consider(rho)
    _, key, rho, normal, rows = best
    admissible = sorted(r for r, v in scanned.items() if _a2c_admissible(v))
    record = {
        "roll_from_a4c_deg": rho,
        "angle_from_a4c_on_a2c_side_deg": round((side * rho) % 180.0, 2),
        "a2c_side_sign": side,
        "tested_fan": {"sector_deg": A2C_FAN_SECTOR_DEG, "depth_mm": round(1000 * depth_m, 1)},
        "admissible_rolls_deg": [admissible[0], admissible[-1], len(admissible)],
        "rv_cavity_pixels_by_frame": rows["rv_cavity_pixels"],
        "ra_cavity_pixels_by_frame": rows["ra_cavity_pixels"],
        "rv_myocardium_px": rows["rv_myocardium_pixels"],
        "rv_myocardium_tolerance_px": A2C_RV_MYOCARDIUM_TOLERANCE_PX,
        "rv_myocardium_tolerated": max(rows["rv_myocardium_pixels"]) > 0,
        "rv_section_zero_in_every_frame": max(rows["rv_myocardium_pixels"]) == 0
        and max(rows["rv_cavity_pixels"]) == 0,
        "lv_section_mm2_by_frame": [round(v, 0) for v in rows["lv_mm2"]],
        "la_section_mm2_by_frame": [round(v, 0) for v in rows["la_mm2"]],
        "la_section_mm2_by_frame_a4c": [round(v, 0) for v in la_a4c],
        "la_fraction_of_a4c_min": round(
            min(a / max(b, 1.0) for a, b in zip(rows["la_mm2"], la_a4c, strict=True)), 2
        ),
        "mitral_leaflet_in_plane_fraction": float(np.mean(rows["mitral_in_plane"])),
        "aortic_root_and_lvot_pixels_by_frame": rows["root_pixels"],
        "coronary_sinus": {
            "in_scene": False,
            "note": "the scene holds no coronary vein (coronary_veins are not part of the template "
            "contract, the venous stubs are left out): the sinus itself cannot be cut; the plane "
            "is judged by its distance to the inferior-most point of the mitral annulus ring "
            "(label 37), the posterior-inferior groove where the sinus runs",
            "groove_distance_mm_by_frame": [round(v, 1) for v in rows["cs_distance_mm"]],
            "groove_cut_in_every_frame": bool(key[1]),
            "groove_cut_fraction_of_frames": round(key[2], 3),
            "groove_radius_mm": 1000 * A2C_CS_RADIUS_M,
        },
    }
    return beam, normal, rho, record


APICAL_WINDOW_IN_PLANE_DEG = 10.0
APICAL_WINDOW_OUT_OF_PLANE_DEG = 0.0
APICAL_WALL_COST_PER_MM = 0.25
APICAL_ANGLE_COST_PER_DEG = 0.15
"""Apical window search. Beams that reach the LV apex are tilted from the long axis within
``IN_PLANE`` (inside the recorded A4C plane) and ``OUT_OF_PLANE`` degrees (5 degree steps; the
plane's tilt out of the long axis is the later aortic-root tilt about the probe, so none here); the
cost of a window is the lung path (mean over the fan, plus the central beam once more), twice the
bone and gas path, ``WALL_COST_PER_MM`` per mm of chest wall from the skin to the epicardial apex
and ``ANGLE_COST_PER_DEG`` per degree of tilt (the long axis is the neutral window)."""


def _apical_window(vol, lm, recorded):
    """``(beam, skin point, record)``: the apical window with the lowest cost (see the constants);
    ``beam`` runs from the skin to the apex. The record lists the chosen window and the long-axis
    window it replaces. Searched once per scene, landmarks and recorded plane: every apical view
    shares it (copies are returned)."""
    import copy

    key = (id(lm), tuple(np.asarray(recorded["a4c"]["normal"], float).tolist()))
    cache = vol.__dict__.setdefault("_apical_window_cache", {})
    if key not in cache:
        cache[key] = (lm, _search_apical_window(vol, lm, recorded))
    return copy.deepcopy(cache[key][1])


def _search_apical_window(vol, lm, recorded):
    ed = lm.ed
    b00 = -lm.long_axis
    n0 = np.asarray(recorded["a4c"]["normal"], float)
    n0 = unit(n0 - (n0 @ b00) * b00)
    r0 = unit(np.cross(n0, b00))
    inside_ids = (*VENTRICULAR_WALL, *ATRIAL_WALL, *CHAMBERS.values())
    ins = np.arange(-APICAL_WINDOW_IN_PLANE_DEG, APICAL_WINDOW_IN_PLANE_DEG + 1e-9, 5.0)
    outs = np.arange(-APICAL_WINDOW_OUT_OF_PLANE_DEG, APICAL_WINDOW_OUT_OF_PLANE_DEG + 1e-9, 5.0)
    best, neutral = None, None
    for a_in in ins:
        for a_out in outs:
            beam = rotate(rotate(b00, n0, a_in), r0, a_out)
            skin = skin_exit(vol, ed, lm.apex, -beam)
            if skin is None:
                continue
            steps = skin + np.arange(0.0, 0.20, 0.0005)[:, None] * beam
            inside = np.isin(vol.heart_ids(ed, steps), inside_ids)
            if not inside.any():
                continue
            entry = float(np.argmax(inside) * 0.5)
            dist = float(np.linalg.norm(lm.apex - skin))
            probe = Probe(skin, beam, r0, dist + 0.12, 70.0)
            m = fan_metrics(vol, ed, probe)
            cost = (
                obstruction_cost(m, central_lung=True)
                + MISSED_COST * m["unknown_fraction"]
                + APICAL_WALL_COST_PER_MM * entry
                + APICAL_ANGLE_COST_PER_DEG * float(np.hypot(a_in, a_out))
            )
            row = {
                "in_plane_deg": float(a_in),
                "out_of_plane_deg": float(a_out),
                "skin_to_epicardial_mm": entry,
                "lung_mm_mean": round(m["lung_mm_mean"], 1),
                "lung_mm_central": m["lung_mm_central"],
                "bone_mm_mean": round(m["bone_mm_mean"], 1),
                "cost": round(float(cost), 2),
            }
            if a_in == 0.0 and a_out == 0.0:
                neutral = row
            if best is None or cost < best[0]:
                best = (cost, beam, skin, row)
    if best is None:
        raise ViewRefused("no apical window: no beam to the apex leaves the chest model")
    return best[1], best[2], {**best[3], "long_axis_window": neutral}


def _apical(name, vol, lm, recorded):
    """The apical views share one skin point: where the LV long axis leaves the chest beyond the
    apex. A4C family planes contain that point and the beam, tilted about the lateral axis (as the
    repo's A4C rule tilts the base away from the aortic root, here by as much as the root needs)."""
    ed, es = lm.ed, lm.es
    info = {"view": name, "title": VIEW_TITLES[name]}
    b0, skin, window = _apical_window(vol, lm, recorded)
    info["apical_window"] = window
    # The heart sits deep in the chest: the fan tip is moved inward along the long axis so that it
    # lies FAN_TIP_ABOVE_APEX_M above the epicardial LV apex; the anatomical skin point is kept.
    skin_anatomical = skin
    entry = window["skin_to_epicardial_mm"] / 1000
    shift = max(0.0, entry - FAN_TIP_ABOVE_APEX_M)
    skin = skin_anatomical + shift * b0
    info["probe_shifted_inward"] = True
    info["skin_point_anatomical_mm"] = (1000 * skin_anatomical).round(1).tolist()
    info["probe_origin_virtual_mm"] = (1000 * skin).round(1).tolist()
    info["probe_shift_mm"] = round(1000 * shift, 1)
    info["skin_to_epicardial_apex_mm"] = round(1000 * entry, 1)
    n0 = recorded["a4c"]["normal"]
    n0 = unit(np.asarray(n0, float) - (np.asarray(n0, float) @ b0) * b0)
    r0 = unit(np.cross(n0, b0))  # lateral axis of the A4C plane
    av = lm.aortic
    phases = [ed, (ed + es) // 2, es]
    info["skin_point_mm"] = info["skin_point_anatomical_mm"]
    info["skin_to_apex_mm"] = round(1000 * float(np.linalg.norm(skin_anatomical - lm.apex)), 1)

    def plane(tau, rho=0.0):
        beam = rotate(b0, r0, tau)
        normal = rotate(rotate(n0, r0, tau), beam, rho)
        return beam, unit(normal)

    def good_areas(beam, normal, minimum=250.0):
        a = _areas(vol, skin, beam, normal, phases)
        return min(min(v) for v in a.values()) >= minimum

    # the sign of the tilt that moves the plane away from the aortic valve
    away = 1.0 if abs(plane(5.0)[1] @ (av - skin)) > abs(plane(0.0)[1] @ (av - skin)) else -1.0
    right_of = lm.lv - lm.rv
    coverage = list(CHAMBER_CLASSES.values())
    extra = []
    sector0 = 70.0
    if name in ("a4c", "a4c_lv"):
        chosen = None
        for k in range(0, 31):
            tau = away * k
            beam, normal = plane(tau)
            roots = root_in_plane(vol, lm, skin, normal)
            if max(roots) == 0 and good_areas(beam, normal):
                chosen = (tau, beam, normal, roots)
                break
        if chosen is None:
            raise ViewRefused(f"{name}: no posterior tilt up to 30 degrees clears the aortic root")
        tau, beam, normal, roots = chosen
        info.update(
            tilt_deg=tau,
            roll_deg=0.0,
            aortic_root_voxels_in_plane_by_frame=roots,
            valves_cut_fraction_of_frames=_valves_cut(vol, skin, normal),
        )
        info["plane"] = (
            "A4C plane at the apex skin point, tilted posteriorly until the aortic root is out"
        )
        if name == "a4c_lv":
            coverage = [CHAMBER_CLASSES["LV"]]
            sector0 = 55.0
    elif name == "a5c":
        chosen = None
        for k in range(0, 31):
            for rho in np.arange(-20.0, 20.01, 0.25):
                tau = -away * k
                beam, normal = plane(tau, rho)
                d = abs(normal @ (av - skin))
                if d <= 0.0005 and (chosen is None or d < chosen[0]) and good_areas(beam, normal):
                    chosen = (d, tau, rho, beam, normal)
            if chosen is not None:
                break
        if chosen is None:
            raise ViewRefused(
                "a5c: no anterior tilt up to 30 degrees puts the aortic valve centre in the plane"
            )
        d, tau, rho, beam, normal = chosen
        info.update(
            tilt_deg=tau,
            roll_deg=float(rho),
            aortic_valve_centre_distance_mm=round(1000 * d, 2),
            aortic_root_voxels_in_plane_by_frame=root_in_plane(vol, lm, skin, normal),
        )
        info["plane"] = (
            "A4C plane tilted anteriorly until the aortic valve centre lies in the plane"
        )
        extra = [av]
    elif name == "a4c_rv":
        # RV-focused apical four-chamber (ASE): the plane that holds the LV apex and the tricuspid
        # annulus center (the apical four-chamber plane of the right heart), rolled about that line
        # to a plausible RV basal diameter at end diastole (``rv_basal_width``). The fan tip is the
        # skin point of the LV-focused view moved into the plane, the beam the LV long axis
        # projected into it. Admissible: the mitral annulus center within RV_LANDMARK_IN_PLANE_M
        # x 2 of the plane (the crux lies between the annuli), four chambers cut, at most a sliver
        # of aortic root or LVOT in the plane (ROOT_SLIVER_VOXELS per frame). Chosen: an RV basal
        # width of at most RV_WIDTH_PLAUSIBLE_M where a roll has one, then the RV:LV basal width
        # ratio closest to RV_LV_RATIO_TARGET (achieved values recorded). No admissible roll:
        # ValueError.
        allp = list(range(0, vol.phases, max(1, vol.phases // 8)))
        line = unit(lm.tricuspid - lm.apex)
        ref = unit(n0 - (n0 @ line) * line)

        def candidate(rho):
            normal = unit(rotate(ref, line, rho))
            origin = skin - ((skin - lm.apex) @ normal) * normal
            beam = unit(b0 - (b0 @ normal) * normal)
            mitral_d = abs((lm.mitral - origin) @ normal)
            if mitral_d > 2 * RV_LANDMARK_IN_PLANE_M:
                return None
            roots = root_in_plane(vol, lm, origin, normal)
            if max(roots) > ROOT_SLIVER_VOXELS:
                return None
            a = _areas(vol, origin, beam, normal, allp)
            if min(min(v) for k, v in a.items() if k != "RV") < 150.0:
                return None
            width = rv_basal_width(vol, lm, origin, beam, normal)
            if width is None:
                return None
            return {
                "origin": origin,
                "beam": beam,
                "normal": normal,
                "roots": roots,
                "min_rv_area": min(a["RV"]),
                "mitral_d": mitral_d,
                **width,
            }

        def better(c, best):
            """Plausible, not widest: an RV basal width within RV_WIDTH_PLAUSIBLE_M where any roll
            has one, then the RV:LV basal ratio closest to RV_LV_RATIO_TARGET."""
            if best is None:
                return True

            def rank(x):
                return (
                    x["rv_width_m"] > RV_WIDTH_PLAUSIBLE_M,
                    abs(x["ratio"] - RV_LV_RATIO_TARGET),
                )

            return rank(c) < rank(best)

        best = None
        for rho in np.arange(-90.0, 90.01, 3.0):
            c = candidate(rho)
            if c is not None and better(c, best):
                best = {**c, "rho": float(rho)}
        if best is None:
            raise ViewRefused(
                "a4c_rv: no roll about the line from the LV apex to the tricuspid annulus centre "
                "cuts all four chambers with the mitral annulus near it and at most a sliver of "
                "aortic root or LVOT"
            )
        for rho in np.arange(best["rho"] - 3.0, best["rho"] + 3.001, 0.5):
            c = candidate(rho)
            if c is not None and better(c, best):
                best = {**c, "rho": float(rho)}
        skin = best["origin"]
        info["probe_origin_virtual_mm"] = (1000 * skin).round(1).tolist()
        beam, normal, roots = best["beam"], best["normal"], best["roots"]
        # the narrow RV fan is centered on the RV with the septum and part of the LV kept inside: the
        # central beam, kept in the plane, goes from the fan tip through the point between the RV
        # cavity center and the septum (RV_AIM_TOWARD_SEPTUM of the way to the LV cavity center of
        # the plane, end diastole); the roll and the basal widths above are those of the LV
        # long-axis beam
        slab = {}
        for key, ids in (("rv", CHAMBERS["RV"]), ("lv", CHAMBERS["LV"])):
            pts = vol.voxel_points(ed, ids)
            slab[key] = pts[abs((pts - skin) @ normal) < RV_CENTRE_SLAB_M]
        if len(slab["rv"]) >= 50 and len(slab["lv"]) >= 50:
            rv_c, lv_c = slab["rv"].mean(axis=0), slab["lv"].mean(axis=0)
            to_centre = rv_c + RV_AIM_TOWARD_SEPTUM * (lv_c - rv_c) - skin
            steered = unit(to_centre - (to_centre @ normal) * normal)
            info["rv_centre_steer_deg"] = round(
                float(np.degrees(np.arccos(np.clip(steered @ beam, -1, 1)))), 1
            )
            beam = steered
        info.update(
            tilt_deg=round(float(np.degrees(np.arccos(np.clip(beam @ b0, -1, 1)))), 1),
            roll_deg=best["rho"],
            roll_about_apex_tricuspid_line_deg=best["rho"],
            min_rv_area_mm2=round(float(best["min_rv_area"]), 0),
            aortic_root_voxels_in_plane_by_frame=roots,
            rv_basal_width_mm_ed=round(1000 * best["rv_width_m"], 1),
            lv_basal_width_mm_ed=round(1000 * best["lv_width_m"], 1),
            rv_lv_basal_ratio_ed=round(best["ratio"], 2),
            rv_width_within_plausible=bool(best["rv_width_m"] <= RV_WIDTH_PLAUSIBLE_M),
            mitral_centre_distance_to_plane_mm=round(1000 * best["mitral_d"], 1),
            valves_cut_fraction_of_frames=_valves_cut(vol, skin, normal),
        )
        info["plane"] = (
            "plane through the LV apex and the tricuspid annulus centre, rolled about that line "
            "to an RV:LV basal width ratio near 0.85 at an RV basal width of at most 42 mm where "
            "possible, mitral annulus near the plane, at most a sliver of aortic root or LVOT"
        )
        coverage = [CHAMBER_CLASSES["RV"], CHAMBER_CLASSES["RA"], CHAMBER_CLASSES["LV"]]
        sector0 = 70.0
    elif name == "a2c":
        base = float(np.linalg.norm(0.5 * (lm.mitral + lm.tricuspid) - skin))
        beam, normal, rho, record = _a2c_roll(vol, lm, skin, b0, n0, base)
        info.update(
            tilt_deg=0.0,
            roll_deg=float(rho),
            a2c=record,
            rv_myocardium_px=record["rv_myocardium_px"],
            rv_myocardium_tolerated=record["rv_myocardium_tolerated"],
        )
        info["plane"] = (
            "A4C probe origin; plane through the LV apex and the mitral annulus centre, rolled "
            "about the LV long axis to the roll nearest 60 degrees from the A4C (the side away "
            "from the A3C) with no RV or RA cavity and at most "
            f"{A2C_RV_MYOCARDIUM_TOLERANCE_PX} RV myocardium pixels per frame in the tested fan "
            "and no LVOT or aortic root, then preferring a roll without myocardium, then the one "
            "that cuts the posterior-inferior mitral annulus groove (where the coronary sinus "
            "runs), then the largest LV section"
        )
        right_of = lm.anterior
        coverage = [CHAMBER_CLASSES["LV"], CHAMBER_CLASSES["LA"]]
    elif name == "a3c":
        beam = b0
        normal = unit(np.cross(beam, av - skin))
        info.update(
            tilt_deg=0.0, roll_deg=float(np.degrees(np.arccos(np.clip(abs(normal @ n0), -1, 1))))
        )
        info["plane"] = (
            "plane through the apex skin point, the long axis and the aortic valve centre"
        )
        right_of = lm.aortic - lm.lv
        coverage = [CHAMBER_CLASSES["LV"], CHAMBER_CLASSES["LA"]]
        extra = [av]
    else:
        raise ValueError(name)
    if name in ("a4c", "a5c"):
        # the sector of a four- or five-chamber view is centered on the crux (between the mitral and
        # tricuspid annulus centers), so that both ventricles and both atria lie in the fan: the
        # central beam is turned inside the plane from the LV long axis to the crux
        crux = 0.5 * (lm.mitral + lm.tricuspid)
        to_crux = crux - skin
        steered = unit(to_crux - (to_crux @ normal) * normal)
        info["crux_steer_deg"] = round(
            float(np.degrees(np.arccos(np.clip(steered @ beam, -1, 1)))), 1
        )
        beam = steered
    target = lm.apex
    info["crop_near_field"] = True
    probe = probe_from(skin, beam, normal, 0.25, 70.0, 0.0, right_of)
    m = fan_metrics(vol, ed, probe)
    cand = Candidate(skin, beam, normal, target, 0.0, m, 0.0, {})
    return _finish(
        name, vol, lm, cand, normal, right_of, coverage, None, sector0, False, info, 1, extra
    )


# ------------------------------------------------------------------ short axis from the PLAX pose
def long_axis_frame(vol, lm, phase):
    """``(annulus, apex, unit axis)`` of the LV long axis in ``phase``: the mitral annulus ring
    centroid (label 37, the leaflet centroid without a ring) and the LV voxel farthest from it."""
    ring = vol.voxel_points(phase, (37,))
    annulus = ring.mean(0) if len(ring) else lm.mitral
    lv = vol.voxel_points(phase, CHAMBERS["LV"])
    apex = lv[np.argmax(np.linalg.norm(lv - annulus, axis=1))]
    return annulus, apex, unit(apex - annulus)


def _plane_normal(beam, elevation):
    return unit(np.cross(beam, elevation))


def _tilt_to_reach(origin, beam, elevation, target, limit_deg=60.0, step=0.1):
    """Beam tilt (degrees, about the elevation axis, smallest magnitude) that puts ``target`` in
    the plane of the tilted beam and the elevation axis; ``None`` if none exists up to the limit."""
    tilts = np.arange(-limit_deg, limit_deg + 1e-9, step)
    dist = np.array(
        [(target - origin) @ _plane_normal(rotate(beam, elevation, t), elevation) for t in tilts]
    )
    crossing = np.nonzero(np.sign(dist[:-1]) * np.sign(dist[1:]) <= 0)[0]
    if not len(crossing):
        return None
    k = crossing[np.argmin(abs(tilts[crossing]))]
    t0, t1, d0, d1 = tilts[k], tilts[k + 1], dist[k], dist[k + 1]
    return float(t0 if d0 == d1 else t0 + (t1 - t0) * d0 / (d0 - d1))


def level_along_long_axis(vol, lm, origin, normal, phase):
    """Where the plane crosses the long axis in ``phase``: distance (m) from the mitral annulus
    along the axis and its fraction of the annulus-apex length (None when parallel)."""
    annulus, apex, axis = long_axis_frame(vol, lm, phase)
    length = float(np.linalg.norm(apex - annulus))
    if abs(axis @ normal) < 1e-6:
        return None, None
    s = float(((origin - annulus) @ normal) / (axis @ normal))
    return s, s / length


PSAX_MV_APICAL_LIMIT_M = 0.020
PSAX_MV_TEST_SECTOR_DEG = 100.0  # the widest fan any view takes (fit_fan max_sector)
"""The mitral short-axis plane may lie at most this far apical of the mitral leaflet tips."""
PSAX_MV_TILT_STEP_DEG = 0.5
PSAX_MV_ROTATION_LIMIT_DEG = 40.0
PSAX_MV_MAX_TESTED = 600
PSAX_AV_ROTATION_LIMIT_DEG = 30.0
"""The aortic short-axis plane is turned about the beam by up to this much from the 90 degrees of
the PLAX rotation to stand perpendicular to the aortic root axis."""
PSAX_AV_SECTORS = 3


def _plane_after(beam0, elevation, tilt, extra_deg=0.0):
    """``(beam, normal)`` of the short-axis plane of the PLAX beam tilted by ``tilt`` degrees about
    the PLAX elevation axis, then turned by ``extra_deg`` about the beam from the 90 degrees of the
    rotation."""
    beam = rotate(beam0, elevation, tilt)
    lateral = rotate(elevation, beam, extra_deg) if extra_deg else elevation
    return beam, _plane_normal(beam, lateral)


def _fan_pixels(vol, origin, beam, normal, depth_m, sector_deg, pixel=SEARCH_PIXEL_M):
    """``(points, mask)`` of the pixels of the plane (beam ``beam``, normal ``normal``) of a fan of
    ``sector_deg`` to ``depth_m`` from ``origin``: the pixels' world points in the fan."""
    probe = probe_from(origin, beam, normal, depth_m, sector_deg)
    half = depth_m * np.sin(np.deg2rad(min(sector_deg / 2, 89)))
    x = np.arange(-half, half, pixel) + pixel / 2
    z = np.arange(0, depth_m, pixel) + pixel / 2
    X, Z = np.meshgrid(x, z)
    inside = probe.fan_mask(X, Z)
    return probe, probe.point(X[inside], Z[inside]), X[inside], Z[inside]


def _psax_mv_plane(vol, lm, plax, annulus, apex, axis, tip_level_m, info):
    """The mitral short-axis plane: the PLAX probe origin, the beam tilted about the PLAX elevation
    axis and the plane turned about the beam by up to ``PSAX_MV_ROTATION_LIMIT_DEG`` from the 90
    degrees, to a plane that crosses the LV long axis (end diastole) at the mitral leaflet tips or
    at most ``PSAX_MV_APICAL_LIMIT_M`` apical of them, with no left atrial cavity pixel (the
    appendage is part of the left atrial cavity) in the tested fan in any frame. Among the planes
    that do, the one nearest perpendicular to the LV long axis. None: ValueError."""
    origin, beam0, elevation = plax.origin, plax.axis, plax.elevation
    reach = float(np.linalg.norm(lm.mitral - origin)) + 0.100
    candidates = []
    for extra in np.arange(-PSAX_MV_ROTATION_LIMIT_DEG, PSAX_MV_ROTATION_LIMIT_DEG + 1e-9, 2.0):
        for tilt in np.arange(-60.0, 60.0 + 1e-9, PSAX_MV_TILT_STEP_DEG):
            beam, normal = _plane_after(beam0, elevation, tilt, float(extra))
            along = float(axis @ normal)
            if abs(along) < 1e-6:
                continue
            level = float(((origin - annulus) @ normal) / along)
            offset = level - tip_level_m
            if 0.0 <= offset <= PSAX_MV_APICAL_LIMIT_M:
                angle = float(np.degrees(np.arccos(np.clip(abs(along), 0, 1))))
                candidates.append((angle, offset, float(tilt), float(extra)))
    candidates.sort()
    best, tried = None, len(candidates)
    for angle, offset, tilt, extra in candidates[:PSAX_MV_MAX_TESTED]:
        beam, normal = _plane_after(beam0, elevation, tilt, extra)
        _, pts, _, _ = _fan_pixels(vol, origin, beam, normal, reach, PSAX_MV_TEST_SECTOR_DEG)
        la = [int((vol.heart_ids(t, pts) == CHAMBERS["LA"]).sum()) for t in range(vol.phases)]
        if max(la) == 0:
            best = (offset, angle, tilt, extra, beam, normal, la)
            break
    if best is None:
        raise ViewRefused(
            "psax_mv: no beam tilt and turn of the PLAX probe gives a plane at or at most "
            f"{1000 * PSAX_MV_APICAL_LIMIT_M:.0f} mm apical of the mitral leaflet tips without a "
            f"left atrial pixel in the fan in every frame ({tried} planes reached that level)"
        )
    offset, angle, tilt, extra, beam, normal, la = best
    info.update(
        plane_offset_apical_of_tips_mm=round(1000 * offset, 2),
        plane_normal_to_long_axis_angle_deg=round(angle, 2),
        extra_rotation_about_beam_deg=extra,
        la_pixels_in_fan_by_frame=la,
        tested_fan={
            "sector_deg": PSAX_MV_TEST_SECTOR_DEG,
            "depth_mm": round(1000 * reach, 1),
            "pixel_mm": 1.5,
        },
    )
    return tilt, beam, normal


def _psax_av_plane(vol, lm, plax, target, info):
    """The aortic short-axis plane: through the aortic cusps (the valve's leaflet centroid), the
    PLAX probe origin, the beam tilted about the PLAX elevation axis (the smallest tilt that
    reaches the cusps) and the plane turned about the beam by up to
    ``PSAX_AV_ROTATION_LIMIT_DEG`` from the 90
    degrees to stand as near as possible perpendicular to the aortic root axis."""
    origin, beam0, elevation = plax.origin, plax.axis, plax.elevation
    root = lm.root_axis
    best = None
    for extra in np.arange(-PSAX_AV_ROTATION_LIMIT_DEG, PSAX_AV_ROTATION_LIMIT_DEG + 1e-9, 1.0):
        lateral = elevation
        tilts = np.arange(-60.0, 60.0 + 1e-9, 0.25)
        dist = []
        for t in tilts:
            _, normal = _plane_after(beam0, lateral, t, extra)
            dist.append((target - origin) @ normal)
        dist = np.asarray(dist)
        crossing = np.nonzero(np.sign(dist[:-1]) * np.sign(dist[1:]) <= 0)[0]
        if not len(crossing):
            continue
        k = crossing[np.argmin(abs(tilts[crossing]))]
        t0, t1, d0, d1 = tilts[k], tilts[k + 1], dist[k], dist[k + 1]
        tilt = float(t0 if d0 == d1 else t0 + (t1 - t0) * d0 / (d0 - d1))
        beam, normal = _plane_after(beam0, lateral, tilt, extra)
        angle = float(np.degrees(np.arccos(np.clip(abs(root @ normal), 0, 1))))
        if best is None or angle < best[0]:
            best = (angle, tilt, float(extra), beam, normal)
    if best is None:
        raise ViewRefused("psax_av: no beam tilt up to 60 degrees brings the aortic cusps in plane")
    angle, tilt, extra, beam, normal = best
    info.update(
        root_axis_to_plane_normal_angle_deg=round(angle, 2),
        extra_rotation_about_beam_deg=extra,
        root_axis=root.round(4).tolist(),
    )
    return tilt, beam, normal


def _psax_av_record(vol, lm, probe, normal, info):
    """Cusp visibility and the classic arrangement of the aortic short axis: leaflet voxels of the
    aortic valve within 1.5 mm of the plane (per frame, and the sectors of 120 degrees about the
    valve center that hold cusp leaflet at end diastole), and where the pulmonary valve, left
    atrium and right atrium lie (RVOT anterior, LA posterior, RA left of the screen)."""
    centre = lm.aortic
    px = []
    for t in range(vol.phases):
        leaf = vol.voxel_points(t, LEAFLETS["aortic"])
        px.append(int((abs((leaf - probe.origin) @ normal) < VALVE_HALF_WIDTH_M).sum()))
    leaf = vol.voxel_points(lm.ed, LEAFLETS["aortic"])
    near = leaf[abs((leaf - probe.origin) @ normal) < VALVE_HALF_WIDTH_M]
    sectors = 0
    if len(near):
        rel = near - centre
        angle = np.degrees(np.arctan2(rel @ probe.axis, rel @ probe.lateral)) % 360.0
        for k in range(PSAX_AV_SECTORS):
            width = 360.0 / PSAX_AV_SECTORS
            sectors += int(((angle >= k * width) & (angle < (k + 1) * width)).sum() >= 15)
    ed = lm.ed

    def at(points):
        rel = np.asarray(points) - probe.origin
        return np.array([rel @ probe.lateral, rel @ probe.axis])

    av = at(centre)
    la = at(vol.voxel_points(ed, CHAMBERS["LA"]).mean(0))
    ra = at(vol.voxel_points(ed, CHAMBERS["RA"]).mean(0))
    pv = at(lm.pulmonary)
    info.update(
        aortic_leaflet_voxels_in_plane_by_frame=px,
        cusp_sectors_with_leaflet_of_3_ed=sectors,
        pulmonary_valve_anterior_of_aortic=bool(pv[1] < av[1]),
        la_posterior_of_aortic=bool(la[1] > av[1]),
        ra_left_of_screen_of_aortic=bool(ra[0] < av[0]),
    )


def _psax_from_plax(name, vol, lm, recorded):
    """Short-axis plane derived from the PLAX probe pose like a sonographer does: same skin point
    and beam, plane rotated 90 degrees clockwise about the beam (its normal is then the PLAX
    lateral axis); the beam is tilted (fanned, about the PLAX elevation axis = the PSAX lateral
    axis) to the level of the view, judged at end diastole:

    * ``psax_mv``: at or just apical of the mitral leaflet tips, no left atrium in the fan
      (``_psax_mv_plane``);
    * ``psax_av``: the aortic cusps, the plane as near perpendicular to the aortic root axis as the
      turn about the beam allows (``_psax_av_plane``);
    * Mid and apical levels use the specified fraction from the mitral annulus to the apex."""
    plax, plax_info = build_view("plax", vol, lm, recorded)
    ed = lm.ed
    origin, beam0 = plax.origin, plax.axis
    elevation = plax.elevation  # the PLAX plane normal; lies in the short-axis plane
    annulus, apex, axis = long_axis_frame(vol, lm, ed)
    info = {
        "view": name,
        "title": VIEW_TITLES[name],
        "derived_from": "plax",
        "derives_from_plax_pose": True,
        "plax_origin_mm": (1000 * origin).round(2).tolist(),
        "plax_beam_axis": beam0.round(5).tolist(),
        "rotation_about_beam_deg": PSAX_ROTATION_DEG,
        "rotation_sense": "clockwise seen from the probe along the beam",
        "level_judged_at": "end diastole",
        "probe_pressed_in_mm": plax_info.get("probe_pressed_in_mm"),
        "skin_point_mm": plax_info.get("skin_point_mm"),
    }
    if name == "psax_av":
        leaflets = vol.voxel_points(ed, LEAFLETS["aortic"])
        target = leaflets.mean(0) if len(leaflets) else lm.aortic
        coverage = [*list(AORTA_LUMEN_CLASSES), CHAMBER_CLASSES["RA"], CHAMBER_CLASSES["LA"]]
        info["plane"] = (
            "PLAX probe rotated 90 deg clockwise, beam tilted to the aortic cusps and the plane "
            "turned about the beam to stand perpendicular to the aortic root axis"
        )
        sector0 = 70.0
        tilt, beam, normal = _psax_av_plane(vol, lm, plax, target, info)
    elif name == "psax_mv":
        leaflets = vol.voxel_points(ed, LEAFLETS["mitral"])
        along = (leaflets - annulus) @ axis
        tips = leaflets[along >= np.percentile(along, 90)]
        d = float(((tips - annulus) @ axis).mean())
        target = annulus + d * axis
        info["level_mm_from_mitral_annulus_ed"] = round(1000 * d, 1)
        coverage = [CHAMBER_CLASSES["LV"], CLASS_INDEX["ventricular myocardium"]]
        info["plane"] = (
            "PLAX probe rotated 90 deg clockwise, beam tilted to the plane at or just apical of "
            "the "
            "mitral leaflet tips with no left atrium in the fan"
        )
        sector0 = 75.0
        tilt, beam, normal = _psax_mv_plane(vol, lm, plax, annulus, apex, axis, d, info)
    elif (fraction := VIEW_SPEC[name].lv_fraction) is not None:
        d = fraction * float(np.linalg.norm(apex - annulus))
        target = annulus + d * axis
        info["level_fraction_annulus_to_apex"] = fraction
        info["level_mm_from_mitral_annulus_ed"] = round(1000 * d, 1)
        coverage = [CHAMBER_CLASSES["LV"], CLASS_INDEX["ventricular myocardium"]]
        info["plane"] = (
            f"PLAX probe rotated 90 deg clockwise, beam tilted to {fraction:.0%} of the LV length"
        )
        sector0 = 75.0
        tilt = _tilt_to_reach(origin, beam0, elevation, target)
        if tilt is None:
            raise ViewRefused(
                f"{name}: no beam tilt up to 60 degrees brings the level into the plane"
            )
        beam = rotate(beam0, elevation, tilt)
        normal = _plane_normal(beam, elevation)
    else:
        raise ValueError(f"{name} is not a PSAX view of the PLAX probe")
    info["beam_tilt_deg"] = round(float(tilt), 2)
    info["beam_tilt_about"] = "PLAX elevation axis (the PLAX plane normal)"
    info["beam_axis"] = beam.round(5).tolist()
    if name == "psax_av":
        info["aortic_valve_distance_to_plane_mm_ed"] = round(
            1000 * abs((target - origin) @ normal), 2
        )
        info["tilt_exceeds_small_limit"] = bool(abs(tilt) > PSAX_AV_TILT_LIMIT_DEG)
    shifts = {}
    for label, phase in (("ed", ed), ("es", lm.es)):
        s, fraction = level_along_long_axis(vol, lm, origin, normal, phase)
        shifts[label] = (s, fraction)
        if name != "psax_av":
            info[f"level_mm_from_mitral_annulus_{label}"] = (
                None if s is None else round(1000 * s, 1)
            )
            info[f"level_fraction_annulus_to_apex_{label}"] = (
                None if fraction is None else round(fraction, 3)
            )
        else:
            leaflets_p = vol.voxel_points(phase, LEAFLETS["aortic"])
            c = leaflets_p.mean(0) if len(leaflets_p) else lm.aortic
            info[f"aortic_centroid_to_plane_mm_{label}"] = round(
                1000 * float((c - origin) @ normal), 1
            )
    if name != "psax_av" and None not in (shifts["ed"][0], shifts["es"][0]):
        info["level_shift_ed_to_es_mm"] = round(1000 * (shifts["es"][0] - shifts["ed"][0]), 1)
        info["level_shift_note"] = (
            "the plane is fixed in space; at end systole it crosses the long axis this many mm "
            "farther from the mitral annulus (negative: closer to it) than at end diastole"
        )
    elif name == "psax_av":
        info["level_shift_ed_to_es_mm"] = round(
            info["aortic_centroid_to_plane_mm_es"] - info["aortic_centroid_to_plane_mm_ed"], 1
        )
        info["level_shift_note"] = (
            "change of the signed distance from the aortic leaflet centroid to the plane, ED to ES"
        )
    best = Candidate(
        origin, beam, normal, target, 0.0, plax_info.get("search_metrics", {}), 0.0, {}
    )
    within = (target, 0.060)
    probe, info = _finish(
        name, vol, lm, best, normal, lm.left, coverage, within, sector0, False, info, 1
    )
    info["clockwise_lateral_dot_patient_left"] = round(float(elevation @ lm.left), 3)
    if name == "psax_av":
        _psax_av_record(vol, lm, probe, normal, info)
    if name == "psax_mv":
        pts = _fan_pixels(vol, probe.origin, probe.axis, normal, probe.depth_m, probe.sector_deg)[1]
        info["la_pixels_in_final_fan_by_frame"] = [
            int((vol.heart_ids(t, pts) == CHAMBERS["LA"]).sum()) for t in range(vol.phases)
        ]
    return probe, info


# --------------------------------------------------------------------------- poses between views
def view_seed(heart, name, variant=None):
    """The one seed of a view's random draws (probe drift, scatterers): crc32 of ``HEART/VIEW``,
    ``VIEW`` being the variant's ``seed_view`` (the nearer endpoint of a pose between two views,
    so lambda 0 and 1 draw exactly what the endpoint views draw)."""
    import zlib

    source = (variant or {}).get("seed_view", name)
    return zlib.crc32(f"{heart}/{source}".encode())


def _carry(v, a, b):
    """``v`` turned by the smallest rotation that takes the unit ``a`` to the unit ``b``."""
    k = np.cross(a, b)
    sin = float(np.linalg.norm(k))
    if sin < 1e-12:
        return np.asarray(v, float)
    angle = np.degrees(np.arctan2(sin, float(a @ b)))
    return rotate(v, k / sin, angle)


def pose_skin_press(probe, info):
    """``(skin point, press)`` of a found pose: the recorded skin point (``skin_point_mm``) and the
    depth the probe face is pressed in along the beam; a pose without one sits on the skin."""
    if info.get("skin_point_mm") is None:
        return np.asarray(probe.origin, float), 0.0
    skin = np.asarray(info["skin_point_mm"], float) / 1000
    return skin, float((probe.origin - skin) @ probe.axis)


def beam_target(probe, lm, name):
    """The point of the central beam of ``probe`` nearest to the landmark its view aims at
    (``ViewSpec.aim``)."""
    point = np.asarray(getattr(lm, VIEW_SPEC[name].aim), float)
    return probe.origin + ((point - probe.origin) @ probe.axis) * probe.axis


def pose_between(vol, lm, a, b, lam):
    """The probe a fraction ``lam`` of the way from view ``a`` to view ``b`` (``a``, ``b``: (name,
    probe, info) of found poses), anatomy-aware: the skin points and the beam targets
    (:func:`beam_target`) are interpolated linearly, the beam aims from the skin at the target (the
    skin point is where the line from the target back through the interpolated skin point leaves
    the body, the nearest skin), the in-plane roll about the beam turns by ``lam`` of the signed
    angle between the endpoints' lateral axes carried onto that beam (a proper rotation, never a
    mirror), and the press asked and the fan (sector, depth start and end) are interpolated
    linearly. The probes are the unpressed poses (``echo_view_press.press_pose`` presses them).
    ``lam`` 0 and 1 return the endpoint probes themselves."""
    (name_a, pa, ia), (name_b, pb, ib) = a, b
    if lam <= 0.0:
        return pa
    if lam >= 1.0:
        return pb
    skin_a, press_a = pose_skin_press(pa, ia)
    skin_b, press_b = pose_skin_press(pb, ib)
    target = (1 - lam) * beam_target(pa, lm, name_a) + lam * beam_target(pb, lm, name_b)
    guess = (1 - lam) * skin_a + lam * skin_b
    skin = skin_exit(vol, lm.ed, target, guess - target)
    if skin is None:
        raise ValueError(f"{name_a} to {name_b} at {lam:.2f}: the beam line leaves no skin")
    axis = unit(target - skin)
    lat_a = unit(in_plane(_carry(pa.lateral, pa.axis, axis), axis))
    lat_b = unit(in_plane(_carry(pb.lateral, pb.axis, axis), axis))
    angle = np.degrees(np.arctan2(float(np.cross(lat_a, lat_b) @ axis), float(lat_a @ lat_b)))
    lateral = unit(rotate(lat_a, axis, lam * angle))
    press = (1 - lam) * press_a + lam * press_b
    return Probe(
        skin + press * axis,
        axis,
        lateral,
        (1 - lam) * pa.depth_m + lam * pb.depth_m,
        (1 - lam) * pa.sector_deg + lam * pb.sector_deg,
        (1 - lam) * pa.depth_min_m + lam * pb.depth_min_m,
    )


def between_variant(a, b, lam):
    """The ``variant`` record of a pose between views ``a`` and ``b``: the pair, ``lambda`` and
    the nearer endpoint, whose seed it draws with."""
    nearer = a if lam < 0.5 else b
    return {"between": [a, b], "lambda": round(float(lam), 4), "seed_view": nearer}


def between_name(a, b, lam):
    return f"{a}~{b}@{lam:.2f}"
