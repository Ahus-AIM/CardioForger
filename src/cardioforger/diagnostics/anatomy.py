"""Fixed native cardiac planes and physical mesh sections for visualization.

Mesh and trajectory arrays remain external. Import performs no file I/O or rendering.
Spatial routines use millimeters after one explicit meters-to-mm conversion.
"""

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cardioforger.core.artifacts import artifact_root

DEFAULT_PLANES = Path(__file__).with_name("anatomy_planes.json")
VIEW_NAMES = ("A2C", "A3C", "A4C", "PLAX", "SAX")
VALVES = {
    "mitral": (37, "MV", "#ffec59"),
    "tricuspid": (36, "TV", "#fe88e4"),
    "aortic": (35, "AV", "#48a7ff"),
}
UNLABELLED = ("unlabelled", "#808080")


class RegionTable(dict):
    """Label to (name, color); a label the table lacks degrades to neutral gray with a warning."""

    def __missing__(self, label):
        warnings.warn(
            f"Region label {label} is not in the regions table; drawn as unlabelled grey",
            stacklevel=2,
        )
        return UNLABELLED


SHELL_THICKNESS_MM = 0.65
CHORD_AREA_MM2 = 0.2
CHORD_DIAMETER_MM = 2 * np.sqrt(CHORD_AREA_MM2 / np.pi)
TRI_PRISM_EDGES = np.array([[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3], [0, 3], [1, 4], [2, 5]])
EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
TRI_EDGES = np.array([[0, 1], [0, 2], [1, 2]])
NAMES = {
    "A2C": "Apical 2 chamber",
    "A3C": "Apical 3 chamber",
    "A4C": "Apical 4 chamber",
    "PLAX": "Parasternal long axis",
    "SAX": "Short axis · mid LV",
}


def project(points, plane):
    delta = points - plane["origin"]
    return np.stack((delta @ plane["u"], delta @ plane["v"]), axis=-1)


def convex_solid_section(vertices, edges, plane):
    """Intersect convex polyhedra with a mathematical plane, including exact hits."""
    polygons = []
    for solid in vertices:
        distance = (solid - plane["origin"]) @ plane["normal"]
        if distance.min() > 1e-9 or distance.max() < -1e-9:
            continue
        points = list(solid[np.abs(distance) <= 1e-9])
        for a, b in edges:
            if distance[a] * distance[b] < 0:
                fraction = distance[a] / (distance[a] - distance[b])
                points.append(solid[a] + fraction * (solid[b] - solid[a]))
        if len(points) < 3:
            continue
        xy = project(np.asarray(points), plane)
        # Uniqueness is only topological; keep the original full-precision coordinate.
        _, indices = np.unique(np.round(xy, decimals=9), axis=0, return_index=True)
        xy = xy[np.sort(indices)]
        if len(xy) < 3:
            continue
        center = xy.mean(axis=0)
        xy = xy[np.argsort(np.arctan2(xy[:, 1] - center[1], xy[:, 0] - center[0]))]
        area = abs(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1))) / 2
        if area > 1e-12:
            polygons.append(xy)
    return polygons


def leaflet_sections(position_mm, triangles, plane, thickness_mm=SHELL_THICKNESS_MM):
    """Exact sections of 0.65 mm physical prisms about each faceted shell triangle.

    Only triangle-referenced nodes define leaflets. Chord attachment/ghost nodes
    cannot enlarge their surfaces. Adjacent faceted physical prisms can overlap.
    """
    faces = position_mm[triangles]
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError("Degenerate leaflet triangle: technical geometry must be rechecked")
    thickness = np.asarray(thickness_mm)
    if thickness.ndim > 1 or (thickness.ndim == 1 and thickness.shape != lengths.shape):
        raise ValueError("Leaflet thickness must be scalar or one value per triangle")
    if not np.isfinite(thickness).all() or np.any(thickness <= 0):
        raise ValueError("Leaflet thickness must be finite positive millimeters")
    offset = (thickness[..., None] / 2) * normals / lengths[:, None]
    prisms = np.concatenate((faces - offset[:, None], faces + offset[:, None]), axis=1)
    return convex_solid_section(prisms, TRI_PRISM_EDGES, plane)


def chord_sections(position_mm, chord_edges, plane, radial_facets=64):
    """Physical finite chord cylinders, with a disclosed 64-gon cross section."""
    solids = []
    angle = np.arange(radial_facets) * (2 * np.pi / radial_facets)
    for first, last in position_mm[chord_edges]:
        direction = last - first
        length = np.linalg.norm(direction)
        if length <= 1e-9:
            raise ValueError("Zero-length chord: technical geometry must be rechecked")
        direction /= length
        seed = np.eye(3)[np.argmin(abs(direction))]
        u = np.cross(direction, seed)
        u /= np.linalg.norm(u)
        v = np.cross(direction, u)
        radius = CHORD_DIAMETER_MM / 2
        ring = radius * (np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v)
        solids.append(np.concatenate((first + ring, last + ring)))
    if not solids:
        return []
    n = radial_facets
    edges = np.array(
        [(i, (i + 1) % n) for i in range(n)]
        + [(n + i, n + (i + 1) % n) for i in range(n)]
        + [(i, i + n) for i in range(n)]
    )
    return convex_solid_section(np.asarray(solids), edges, plane)


def exterior_faces(cells):
    faces = cells[:, np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])].reshape(-1, 3)
    _, indices, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    return faces[indices[counts == 1]]


def surface_section(position, triangles, plane):
    """Exact oriented closed-surface intersection area and centroid in mm units."""
    vertices = position[triangles]
    d = (vertices - plane["origin"]) @ plane["normal"]
    cross = (d.min(1) < 0) & (d.max(1) > 0)
    vertices, d = vertices[cross], d[cross]
    if not len(vertices):
        return 0.0, None
    a, b = TRI_EDGES.T
    crossing = (d[:, a] < 0) != (d[:, b] < 0)
    assert np.all(crossing.sum(1) == 2)
    edge = np.nonzero(crossing)[1].reshape(-1, 2)
    ix = np.arange(len(d))[:, None]
    first, second = TRI_EDGES[edge, 0], TRI_EDGES[edge, 1]
    weight = d[ix, first] / (d[ix, first] - d[ix, second])
    points = vertices[ix, first] + weight[:, :, None] * (vertices[ix, second] - vertices[ix, first])
    direction = np.cross(
        plane["normal"], np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    )
    reverse = np.einsum("ij,ij->i", points[:, 1] - points[:, 0], direction) < 0
    points[reverse] = points[reverse, ::-1]
    xy = np.stack(
        ((points - plane["origin"]) @ plane["u"], (points - plane["origin"]) @ plane["v"]), axis=-1
    )
    twice_area = xy[:, 0, 0] * xy[:, 1, 1] - xy[:, 1, 0] * xy[:, 0, 1]
    signed = twice_area.sum() / 2
    if abs(signed) < 1e-8:
        return 0.0, None
    centroid = ((xy[:, 0] + xy[:, 1]) * twice_area[:, None]).sum(0) / (6 * signed)
    return float(abs(signed)), centroid


def slice_polygons(position, cells, labels, plane):
    vertices = position[cells]
    d = (vertices - plane["origin"]) @ plane["normal"]
    keep = (d.min(1) < 0) & (d.max(1) > 0)
    vertices, d, labels = vertices[keep], d[keep], labels[keep]
    a, b = EDGES.T
    crosses = (d[:, a] < 0) != (d[:, b] < 0)
    polygons, tags = [], []
    for count in (3, 4):
        take = crosses.sum(1) == count
        ids = np.nonzero(crosses[take])[1].reshape(-1, count)
        ix = np.arange(take.sum())[:, None]
        first, second = EDGES[ids, 0], EDGES[ids, 1]
        v, ds = vertices[take], d[take]
        w = ds[ix, first] / (ds[ix, first] - ds[ix, second])
        points = v[ix, first] + w[:, :, None] * (v[ix, second] - v[ix, first])
        xy = np.stack(
            ((points - plane["origin"]) @ plane["u"], (points - plane["origin"]) @ plane["v"]),
            axis=-1,
        )
        c = xy.mean(1, keepdims=True)
        order = np.argsort(np.arctan2(xy[:, :, 1] - c[:, :, 1], xy[:, :, 0] - c[:, :, 0]), axis=1)
        polygons.extend(xy[ix, order])
        tags.extend(labels[take])
    assert len(polygons) == np.count_nonzero(keep) == len(tags)
    return polygons, np.array(tags)


def surface_segments(position, triangles, plane):
    vertices = position[triangles]
    d = (vertices - plane["origin"]) @ plane["normal"]
    take = (d.min(1) < 0) & (d.max(1) > 0)
    vertices, d = vertices[take], d[take]
    a, b = TRI_EDGES.T
    crossings = (d[:, a] < 0) != (d[:, b] < 0)
    ids = np.nonzero(crossings)[1].reshape(-1, 2)
    ix = np.arange(len(d))[:, None]
    first, second = TRI_EDGES[ids, 0], TRI_EDGES[ids, 1]
    weight = d[ix, first] / (d[ix, first] - d[ix, second])
    points = vertices[ix, first] + weight[:, :, None] * (vertices[ix, second] - vertices[ix, first])
    return np.stack(
        ((points - plane["origin"]) @ plane["u"], (points - plane["origin"]) @ plane["v"]), axis=-1
    )


@dataclass
class NativeGeometry:
    """External native mesh with the visualization's established geometry interface."""

    CELLS: np.ndarray
    LABELS: np.ndarray
    TRIANGLES: np.ndarray
    SURFACE_IDS: np.ndarray
    REFERENCE: np.ndarray
    REGIONS: dict
    VIEWS: dict
    LIMITS: dict
    NAMES: dict = field(default_factory=lambda: dict(NAMES))
    CASE: Path | None = None
    CAVITIES: dict = field(init=False)

    def __post_init__(self):
        self.CAVITIES = {
            name: self.TRIANGLES[tag == self.SURFACE_IDS]
            for name, tag in {"LV": 131, "RV": 130, "LA": 133, "RA": 132}.items()
        }

    def slice_polygons(self, position, plane):
        return slice_polygons(position, self.CELLS, self.LABELS, plane)

    surface_section = staticmethod(surface_section)
    surface_segments = staticmethod(surface_segments)

    def anatomy_areas(self, plane, position=None):
        position = self.REFERENCE if position is None else position
        return {
            name: surface_section(position, triangles, plane)[0]
            for name, triangles in self.CAVITIES.items()
        }


def _paths(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    case = directory / "case.npz"
    if not case.is_file():
        case = artifact_root() / "cardiac/passive-valves-v6/source-case/case.npz"
    planes = directory / "fixed-views.json"
    if not planes.is_file():
        planes = DEFAULT_PLANES
    reference = directory / "reference-frame.npz"
    regions = directory / "regions.json"
    return (
        case,
        planes,
        reference if reference.is_file() else None,
        regions if regions.is_file() else None,
    )


def source_files(directory):
    """Fingerprint actual code/configuration and external mesh inputs used."""
    paths = _paths(directory)
    files = {Path(__file__).name: Path(__file__)}
    files.update({p.name: p for p in paths if p is not None})
    return files


def load_geometry(case, *, reference=None, planes=DEFAULT_PLANES, regions=None):
    """Load an external NPZ mesh and fixed planes, without external Python code.

    ``reference`` optionally names a saved ``position`` array in meters. Packaged
    planes retain their recorded fixed limits. An older plane file needs its
    saved reference frame to retain the original panel centers.
    """
    accepted = json.loads(Path(planes).read_text())
    if accepted.get("coordinate_units", "mm") != "mm":
        raise ValueError("Anatomy plane coordinates must use millimeters")
    if float(accepted["common_panel_span_mm"]) != 190:
        raise ValueError("Accepted common physical field has changed")
    with np.load(case, allow_pickle=False) as data:
        cells = data["cells"].copy()
        labels = data["parameters"][:, 10].astype(np.int64)
        triangles = data["triangles"].copy()
        surface_ids = data["surface_ids"].copy()
        positions = data["nodes"].copy() if reference is None else None
    if reference is not None:
        with np.load(reference, allow_pickle=False) as data:
            positions = data["position"].copy()
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError("Finite native reference positions (N,3) required")
    if (
        cells.ndim != 2
        or cells.shape[1] != 4
        or len(labels) != len(cells)
        or triangles.ndim != 2
        or triangles.shape[1] != 3
        or len(surface_ids) != len(triangles)
        or np.any(cells < 0)
        or np.any(triangles < 0)
        or np.any(cells >= len(positions))
        or np.any(triangles >= len(positions))
    ):
        raise ValueError("Native tetrahedron/surface connectivity does not match the reference")
    views = {
        name: {
            key: np.array(value) if isinstance(value, list) else value
            for key, value in accepted["views"][name].items()
        }
        for name in VIEW_NAMES
    }
    for plane in views.values():
        for key in ("origin", "u", "v", "normal"):
            if plane[key].shape != (3,) or not np.isfinite(plane[key]).all():
                raise ValueError("Finite three-component plane vectors required")
        axes = np.stack([plane[key] for key in ("u", "v", "normal")])
        if not np.allclose(axes @ axes.T, np.eye(3), rtol=0, atol=1e-12):
            raise ValueError("Orthonormal anatomy plane axes required")
    palette = (
        json.loads(Path(regions).read_text())
        if regions
        else accepted.get("regions", json.loads(DEFAULT_PLANES.read_text())["regions"])
    )
    geometry = NativeGeometry(
        cells,
        labels,
        triangles,
        surface_ids,
        positions * 1000,
        RegionTable({int(k): v for k, v in palette.items()}),
        views,
        {},
    )
    geometry.CASE = Path(case)
    if "limits_mm" in accepted:
        geometry.LIMITS = {
            name: tuple(np.array(a) for a in accepted["limits_mm"][name]) for name in VIEW_NAMES
        }
    else:
        if reference is None:
            raise ValueError("A legacy plane file requires its reference-frame.npz")
        for name, plane in views.items():
            polygons, tags = geometry.slice_polygons(geometry.REFERENCE, plane)
            heart = np.concatenate(
                [p for p, tag in zip(polygons, tags, strict=True) if 30 <= tag < 40]
            )
            center = (heart.min(axis=0) + heart.max(axis=0)) / 2
            geometry.LIMITS[name] = (center - 95, center + 95)
    return geometry, accepted


def load_from_directory(directory):
    """Use a case or older data directory without requiring helper scripts."""
    case, planes, reference, regions = _paths(directory)
    return load_geometry(case, reference=reference, planes=planes, regions=regions)


def anatomy_source_files(directory):
    """Resolve actual helper/configuration inputs for either supported source layout."""
    directory = Path(directory)
    if not any((directory / name).exists() for name in ("slice_geometry.py", "native_geometry.py")):
        from cardioforger.diagnostics.anatomy import source_files

        return source_files(directory)
    return {
        name: directory / name
        for name in (
            "slice_geometry.py",
            "native_geometry.py",
            "fixed-views.json",
            "reference-frame.npz",
            "regions.json",
        )
    }


def load_anatomy_helper(directory, *, allow_archived=False):
    from types import SimpleNamespace

    from cardioforger.core.artifacts import load_recorded_module

    directory = Path(directory)
    scripts = [directory / name for name in ("slice_geometry.py", "native_geometry.py")]
    if not any(path.exists() for path in scripts):
        from cardioforger.diagnostics import anatomy

        geometry, accepted = anatomy.load_from_directory(directory)
        return anatomy, geometry, accepted
    if not allow_archived:
        raise ValueError("Archived anatomy Python requires explicit --restyle-bundle")
    helper = load_recorded_module("vortical_anatomy_slices", directory / "slice_geometry.py")
    # The helper imports its geometry module itself; route that through the same mapping.
    helper.importlib = SimpleNamespace(
        util=SimpleNamespace(
            spec_from_file_location=lambda name, location: SimpleNamespace(
                loader=SimpleNamespace(exec_module=lambda module: None),
                module=load_recorded_module(name, location),
            ),
            module_from_spec=lambda spec: spec.module,
        )
    )
    helper.GEOMETRY = directory / "native_geometry.py"
    helper.PLANES = directory / "fixed-views.json"
    helper.VALVES["aortic"] = (35, "AV", "#48a7ff")
    geometry, accepted = helper.load_geometry()
    return helper, geometry, accepted
