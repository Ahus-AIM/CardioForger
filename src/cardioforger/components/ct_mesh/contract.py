"""Mesh contract of a candidate four-chamber heart mesh (experimental).

A candidate arrives as arrays in SI units (metres): ``nodes`` (N, 3), ``cells`` (M, 4,
0-based, positive orientation), ``labels`` (M,), ``triangles`` (K, 3, 0-based),
``surface_ids`` (K,) and ``basis`` (M, 3, 3) with the columns fiber, sheet, normal. This is the
form of ``case.npz`` (``original_nodes``, ``cells``, ``parameters[:, 10]``, ``triangles``,
``surface_ids``, ``original_basis``) that ``core/case.py:prepare_case`` writes from TetGen
files, so the prepared main-root12 mesh is a valid reference candidate
(``CandidateMesh.from_case``).

``check_mesh`` returns a ``ContractReport`` of individually named checks. Each check is
``pass``, ``fail``, ``unknown`` (the data needed is missing: never a pass) or ``info``
(numbers only). The checks are the ones the preparation and the solver rely on; the source
line of each dependency is named in the check text. Thresholds are arguments of ``check_mesh``
and are declared in the report.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from cardioforger.components.ct_mesh import pad_checks
from cardioforger.components.ct_mesh import vessel_table as VT
from cardioforger.diagnostics.mesh_quality import signed_tet_volumes, tet_quality
from cardioforger.flow.coarse_flow_geometry import ORIFICE_WALL_OWNERS

# ----------------------------------------------------------------------------- conventions
CHAMBERS = {"RV": (130, 30), "LV": (131, 31), "RA": (132, 32), "LA": (133, 33)}
CAVITY_SURFACES = tuple(surface for surface, _ in CHAMBERS.values())
EPICARDIUM, PAD_FACE = 160, 161
ORIFICE_DISKS = {171: "mitral", 172: "tricuspid", 173: "aortic", 174: "pulmonary"}
ROOT_SURFACES = (175, 176, 177, 178)
# Vein mouths by the default vessel table (case 250's convention: ``vessel_table``): SVC, IVC of
# the RA (flow/right_heart_geometry.py:42) and four PV mouths of the LA
# (flow/coarse_flow_geometry.py:27).
VEIN_CAPS_RIGHT = VT.DEFAULT.vein_caps(lumen=132)
VEIN_CAPS_LEFT = VT.DEFAULT.vein_caps(lumen=133)
VEIN_CAPS = (*VEIN_CAPS_RIGHT, *VEIN_CAPS_LEFT)
CORONARY_VENOUS_APERTURES = 187
# Coronary ostia (ct_mesh/openings.py): bore wall 2404 through the aortic wall, closed on the
# lumen side by the cell-less port disk 188, which belongs to the aortic lumen (no cavity).
OSTIUM_CAP = 188
OSTIUM_WALL = 2404
CAP_SURFACES = (*ORIFICE_DISKS, *VEIN_CAPS, CORONARY_VENOUS_APERTURES, OSTIUM_CAP)
# Cavity surfaces that list each cell-less cap (AV disks close two chambers, with opposite winding).
CAP_CAVITIES = {
    171: (131, 133),
    172: (130, 132),
    173: (131,),
    174: (130,),
    **{v.cap: (v.lumen,) for v in VT.DEFAULT.of_kind("vein")},
    CORONARY_VENOUS_APERTURES: (132,),
    OSTIUM_CAP: (),  # an aortic lumen port disk, in no cavity
}
# valve ring label -> (valve, orifice disk, surfaces its boundary must lie on)
RINGS = {
    34: ("pulmonary", 174, (130, 178)),
    35: ("aortic", 173, (131, 175)),
    36: ("tricuspid", 172, (130, 132)),
    37: ("mitral", 171, (131, 133)),
}
# lumen surfaces of the arterial roots: wall, valve-side disk, distal outlet
ARTERIAL_LUMENS = {"aortic": (175, 173, 176), "pulmonary": (178, 174, 177)}
# Port disks that join an arterial lumen when present (coronary ostia).
ARTERIAL_LUMEN_PORTS = {"aortic": (OSTIUM_CAP,), "pulmonary": ()}
MYOCARDIUM = (30, 31, 32, 33)
REQUIRED_LABELS = (30, 31, 32, 33, 34, 35, 36, 37, 40)
OPTIONAL_LABELS = (42,)
PAD_LABELS = (60, 61)
LEGACY_LABELS = (38, 39, 41)
# Labels of the tetrahedra that own cavity wall triangles (flow geometry: coarse_flow_geometry
# ORIFICE_WALL_OWNERS for LV/LA; right side as found in main-root12 and used by
# valves/right_valve_templates.py:tricuspid_supports for surface 130).
WALL_OWNERS = {
    130: {30, 31, 34, 35, 36},  # 35: the aortic root abuts the RV outflow tract
    131: set(ORIFICE_WALL_OWNERS["LV"]),
    132: {32, 36, 40},  # passive caval walls
    133: set(ORIFICE_WALL_OWNERS["LA"]),
}
SOLVER_SURFACES = (*CAVITY_SURFACES, EPICARDIUM)
BORE_WALL = 2401
FAT = 2001  # simulated epicardial fat (fat_budget.FAT): passive tissue attached to the myocardium
KNOWN_SURFACES = (
    *CAVITY_SURFACES,
    EPICARDIUM,
    PAD_FACE,
    *ORIFICE_DISKS,
    *ROOT_SURFACES,
    *VEIN_CAPS,
    CORONARY_VENOUS_APERTURES,
    OSTIUM_CAP,
    OSTIUM_WALL,
)
# Local faces of a tetrahedron, outward for a positively oriented cell (root_continuity.FACES).
FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])

ROOT12_REFERENCE = {
    "mean_ratio": {"p0": 0.0763, "p1": 0.3837, "p5": 0.5019, "p50": 0.7804, "p95": 0.9475},
    "min_dihedral_deg": {"p0": 8.78, "p1": 22.98, "p5": 28.75, "p50": 48.24, "p95": 61.79},
    "max_dihedral_deg": {"p5": 80.89, "p50": 96.61, "p95": 124.49, "p99": 138.01, "p100": 169.49},
}

PASS, FAIL, UNKNOWN, INFO = "pass", "fail", "unknown", "info"


# ----------------------------------------------------------------------------- containers
@dataclass
class CandidateMesh:
    """Arrays of a candidate mesh; optional fields are ``None`` when not yet produced."""

    nodes: np.ndarray
    cells: np.ndarray
    labels: np.ndarray
    triangles: np.ndarray
    surface_ids: np.ndarray
    basis: np.ndarray
    markers: np.ndarray | None = None  # (N,) TetGen bitmask: 1 x, 2 y, 4 z fixed
    unloaded: np.ndarray | None = None  # (N, 3) m, stress-free state (LoadUnloadedState)
    inflated: np.ndarray | None = None  # (N, 3) m, state the solver starts from
    source: str = ""
    # node ids of the cut ends of arterial/venous vessels (fixed in the solver); the builder's
    # per-node record that replaces surface 159
    vessel_end_nodes: np.ndarray | None = None
    # record of the unloading that produced ``unloaded`` (``unload_record``): re-inflation error
    # of the solver's own mechanics, completeness of the load and det F; ``None`` if not computed
    unload: dict | None = None
    pericardial_sac: dict | None = None
    pa_ancestry: dict | None = None

    @classmethod
    def from_case(cls, path):
        """The reference candidate of a prepared ``case.npz`` (original, not unloaded, nodes)."""
        path = Path(path)
        path = path / "case.npz" if path.is_dir() else path
        metadata_path = path.with_name("case.json")
        metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
        with np.load(path, allow_pickle=False) as data:
            fixed = data["fixed"].astype(np.int64)
            return cls(
                nodes=data["original_nodes"].copy(),
                cells=data["cells"].copy(),
                labels=data["parameters"][:, 10].round().astype(np.int64),
                triangles=data["triangles"].copy(),
                surface_ids=data["surface_ids"].copy(),
                basis=data["original_basis"].copy(),
                markers=fixed[:, 0] + 2 * fixed[:, 1] + 4 * fixed[:, 2],
                unloaded=data["nodes"].copy(),
                inflated=data["initial_position"].copy(),
                source=str(path),
                pericardial_sac=metadata.get("pericardial_sac"),
            )

    @classmethod
    def from_tetgen(cls, directory, *, unit=1e-3):
        """The files ``prepare_case`` reads (``heartT4.*`` and the two state files if present).

        The bases are returned as stored (not orthonormalized) so the contract sees the file.
        """
        directory = Path(directory)
        nodes = np.loadtxt(directory / "heartT4.node", skiprows=1)
        elements = np.loadtxt(directory / "heartT4.ele", skiprows=1, dtype=np.int64)
        surfaces = np.loadtxt(directory / "heartT4.sur", skiprows=1, dtype=np.int64)
        bases = np.loadtxt(directory / "heartT4.bases", skiprows=1)[:, 1:]
        states = {}
        for key, name in (
            ("unloaded", "UnloadedState_Final.node"),
            ("inflated", "InflatedState.node"),
        ):
            file = directory / name
            states[key] = np.loadtxt(file, skiprows=1)[:, 1:4] * unit if file.is_file() else None
        return cls(
            nodes=nodes[:, 1:4] * unit,
            cells=elements[:, 1:5] - 1,
            labels=elements[:, 5],
            triangles=surfaces[:, 1:4] - 1,
            surface_ids=surfaces[:, -1],
            basis=bases.reshape(-1, 3, 3).transpose(0, 2, 1),
            markers=nodes[:, 4].astype(np.int64),
            source=str(directory),
            **states,
        )


@dataclass
class Check:
    name: str
    status: str
    message: str = ""
    numbers: dict = field(default_factory=dict)
    reference: dict | None = None
    legacy_known: bool = False

    def to_dict(self):
        return _clean(
            {
                "name": self.name,
                "status": self.status,
                "message": self.message,
                "numbers": self.numbers,
                "reference": self.reference,
                "legacy_known": self.legacy_known,
            }
        )


@dataclass
class ContractReport:
    checks: list
    meta: dict

    def __getitem__(self, name):
        for check in self.checks:
            if check.name == name:
                return check
        raise KeyError(name)

    def counts(self):
        return {s: sum(c.status == s for c in self.checks) for s in (PASS, FAIL, UNKNOWN, INFO)}

    @property
    def failures(self):
        return [c for c in self.checks if c.status == FAIL]

    @property
    def passed(self):
        """No check failed (unknown checks are not failures but never passes)."""
        return not self.failures

    @property
    def complete(self):
        return not any(c.status == UNKNOWN for c in self.checks)

    @property
    def passed_except_legacy_known(self):
        return all(c.legacy_known for c in self.failures)

    def to_dict(self):
        return _clean(
            {
                "meta": self.meta,
                "counts": self.counts(),
                "passed": self.passed,
                "complete": self.complete,
                "passed_except_legacy_known": self.passed_except_legacy_known,
                "checks": [c.to_dict() for c in self.checks],
            }
        )

    def format(self):
        lines = []
        for c in self.checks:
            tag = c.status.upper() + (" (legacy)" if c.legacy_known and c.status == FAIL else "")
            lines.append(f"{tag:<16}{c.name:<34}{c.message}")
        counts = self.counts()
        lines.append(
            f"pass {counts[PASS]}  fail {counts[FAIL]}  unknown {counts[UNKNOWN]}  "
            f"info {counts[INFO]}"
        )
        return "\n".join(lines)


def _clean(value):
    """JSON-compatible copy (numpy scalars and arrays converted, non-finite floats as strings)."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean(v) for v in (sorted(value) if isinstance(value, set) else value)]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


# ----------------------------------------------------------------------------- topology index
def _tri_keys(triangles, n):
    t = np.sort(np.asarray(triangles, dtype=np.int64), axis=1)
    return (t[:, 0] * n + t[:, 1]) * n + t[:, 2]


def _edge_table(triangles, n):
    """(undirected key, directed key) of the three edges of every triangle."""
    e = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    s = np.sort(e, axis=1)
    return s[:, 0].astype(np.int64) * n + s[:, 1], e[:, 0].astype(np.int64) * n + e[:, 1]


class _Index:
    """Faces of the tetrahedra and lookup of triangles among them."""

    def __init__(self, mesh):
        self.n = len(mesh.nodes)
        cells = np.asarray(mesh.cells, dtype=np.int64)
        self.faces = cells[:, FACES].reshape(-1, 3)
        self.owner = np.repeat(np.arange(len(cells)), 4)
        keys = _tri_keys(self.faces, self.n)
        self.order = np.argsort(keys, kind="stable")
        self.sorted = keys[self.order]
        self.count = self.lookup_count(keys)
        self.boundary = self.count == 1

    def lookup_count(self, keys):
        return np.searchsorted(self.sorted, keys, "right") - np.searchsorted(self.sorted, keys)

    def find(self, triangles):
        """(number of cell faces equal to each triangle, index of the first such face or -1)."""
        keys = _tri_keys(triangles, self.n)
        lo = np.searchsorted(self.sorted, keys)
        count = np.searchsorted(self.sorted, keys, "right") - lo
        face = np.where(count > 0, self.order[np.minimum(lo, len(self.order) - 1)], -1)
        return count, face


def _components(triangles, n):
    """Number of node-connected pieces of a triangle set."""
    nodes, inverse = np.unique(triangles, return_inverse=True)
    inverse = inverse.reshape(-1, 3)
    graph = sparse.coo_matrix(
        (np.ones(len(inverse) * 2), (np.repeat(inverse[:, 0], 2), inverse[:, 1:].ravel())),
        shape=(len(nodes),) * 2,
    )
    return int(csgraph.connected_components(graph, directed=False)[0])


def _cell_components(cells, selected, index, sizes=False):
    """Face-connected pieces of the tetrahedra ``selected`` (bool mask); with ``sizes`` also the
    number of cells of each piece."""
    ids = np.flatnonzero(selected)
    if not len(ids):
        return (0, np.zeros(0, int)) if sizes else 0
    local = np.full(len(cells), -1)
    local[ids] = np.arange(len(ids))
    keys = _tri_keys(index.faces, index.n)
    in_set = selected[index.owner]
    order = np.argsort(keys[in_set], kind="stable")
    k = keys[in_set][order]
    o = local[index.owner[in_set]][order]
    same = np.flatnonzero(k[1:] == k[:-1])
    graph = sparse.coo_matrix((np.ones(len(same)), (o[same], o[same + 1])), shape=(len(ids),) * 2)
    count, piece = csgraph.connected_components(graph, directed=False)
    return (int(count), np.bincount(piece)) if sizes else int(count)


def _surface_volume(x, triangles):
    p = x[triangles]
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6)


def _percentiles(values, q=(0, 1, 5, 50, 95, 99, 100)):
    if not len(values):
        return {}
    return {f"p{p:g}": float(np.percentile(values, p)) for p in q}


def element_quality(x, cells):
    """Mean ratio (1 regular, 0 flat, < 0 inverted) and min/max dihedral angle (deg) per cell.

    The measures of ``diagnostics/mesh_quality.py:tet_quality``, so the numbers agree with the
    mesh audits of the existing model.
    """
    q = tet_quality(x[cells])
    return q["mean_ratio"], q["min_dihedral_deg"], q["max_dihedral_deg"]


# ----------------------------------------------------------------------------- the checks
def _well_formed(mesh):
    n, m, k = len(mesh.nodes), len(mesh.cells), len(mesh.triangles)
    problems = []
    if mesh.nodes.ndim != 2 or mesh.nodes.shape[1] != 3:
        problems.append(f"nodes shape {mesh.nodes.shape}")
    if mesh.cells.shape != (m, 4):
        problems.append(f"cells shape {mesh.cells.shape}")
    if mesh.triangles.shape != (k, 3):
        problems.append(f"triangles shape {mesh.triangles.shape}")
    if len(mesh.labels) != m or len(mesh.surface_ids) != k:
        problems.append("labels/surface_ids length")
    if mesh.basis.shape != (m, 3, 3):
        problems.append(f"basis shape {mesh.basis.shape}")
    if problems:
        return Check("inputs_well_formed", FAIL, "; ".join(problems))
    numbers = {"nodes": n, "cells": m, "triangles": k}
    if not np.isfinite(mesh.nodes).all() or not np.isfinite(mesh.basis).all():
        return Check("inputs_well_formed", FAIL, "non-finite nodes or basis", numbers)
    for name, a in (("cells", mesh.cells), ("triangles", mesh.triangles)):
        if a.size and (a.min() < 0 or a.max() >= n):
            return Check("inputs_well_formed", FAIL, f"{name} index outside [0, {n})", numbers)
    if n**3 >= 2**62:
        return Check("inputs_well_formed", FAIL, "too many nodes for packed face keys", numbers)
    repeated = int((np.sort(mesh.cells, 1)[:, 1:] == np.sort(mesh.cells, 1)[:, :-1]).any(1).sum())
    unused = int(n - len(np.unique(mesh.cells)))
    degenerate = int(
        (np.sort(mesh.triangles, 1)[:, 1:] == np.sort(mesh.triangles, 1)[:, :-1]).any(1).sum()
    )
    numbers.update(
        cells_with_repeated_node=repeated, nodes_in_no_cell=unused, degenerate_triangles=degenerate
    )
    ok = not (repeated or unused or degenerate)
    return Check(
        "inputs_well_formed",
        PASS if ok else FAIL,
        f"{n} nodes, {m} cells, {k} triangles; repeated-node cells {repeated}, "
        f"unused nodes {unused}, degenerate triangles {degenerate}",
        numbers,
    )


def _volumes(mesh, labels):
    volume = signed_tet_volumes(mesh.nodes, mesh.cells)
    bad = int((volume <= 0).sum())
    per_label = {
        int(label): float(volume[labels == label].sum() * 1e6) for label in np.unique(labels)
    }
    return Check(
        "positive_cell_volumes",
        PASS if bad == 0 else FAIL,
        f"{bad} cells with volume <= 0, min {volume.min():.3e} m3, "
        f"total {volume.sum() * 1e6:.1f} ml "
        "(prepare_case takes |det|/6, so an inverted cell would pass silently)",
        {
            "nonpositive": bad,
            "min_m3": float(volume.min()),
            "total_ml": float(volume.sum() * 1e6),
            "ml_by_label": per_label,
        },
    )


def _quality(mesh, reference, min_dihedral_deg, min_mean_ratio):
    ratio, lo, hi = element_quality(mesh.nodes, mesh.cells)
    numbers = {
        "mean_ratio": _percentiles(ratio),
        "min_dihedral_deg": _percentiles(lo),
        "max_dihedral_deg": _percentiles(hi),
        "thresholds": {"min_dihedral_deg": min_dihedral_deg, "min_mean_ratio": min_mean_ratio},
    }
    bad = int(((lo < min_dihedral_deg) | (ratio < min_mean_ratio)).sum())
    numbers["cells_below_threshold"] = bad
    return Check(
        "element_quality",
        PASS if bad == 0 else FAIL,
        f"mean ratio min {ratio.min():.4f} p1 {np.percentile(ratio, 1):.3f} "
        f"p50 {np.median(ratio):.3f}; min dihedral min {lo.min():.2f} deg, "
        f"max dihedral max {hi.max():.1f} deg; {bad} cells below thresholds",
        numbers,
        reference,
    )


def _labels(mesh, legacy, stage):
    labels = np.asarray(mesh.labels)
    present, counts = np.unique(labels, return_counts=True)
    census = {int(a): int(b) for a, b in zip(present, counts, strict=True)}
    allowed = {
        *REQUIRED_LABELS,
        *OPTIONAL_LABELS,
        *PAD_LABELS,
        FAT,
        *(LEGACY_LABELS if legacy else ()),
    }
    required = set(REQUIRED_LABELS) | (set(PAD_LABELS) if stage == "case" else set())
    if mesh.pericardial_sac is not None:
        allowed = (allowed - set(PAD_LABELS)) | {43}
        required = (required - set(PAD_LABELS)) | {43}
    retired = sorted(set(census) & set(LEGACY_LABELS))
    outside = sorted(set(census) - allowed)
    missing = sorted(required - set(census))
    return [
        Check(
            "labels_allowed",
            PASS if not outside else FAIL,
            f"labels present {sorted(census)}; not allowed {outside}"
            + ("; retired proxies admitted (legacy)" if legacy and retired else ""),
            {"census": census, "not_allowed": outside, "retired_present": retired},
        ),
        Check(
            "labels_required_present",
            PASS if not missing else FAIL,
            f"required {sorted(required)} (stage {stage}); missing {missing}",
            {"missing": missing, "optional_42_present": 42 in census},
        ),
    ]


def _basis(mesh, tolerance):
    b = np.asarray(mesh.basis, dtype=np.float64)
    deviation = np.abs(np.einsum("mji,mjk->mik", b, b) - np.eye(3)).max(axis=(1, 2))
    det = np.linalg.det(b)
    left = int((det <= 0).sum())
    numbers = {"max_orthonormality_error": float(deviation.max()), "tolerance": tolerance}
    return [
        Check(
            "basis_orthonormal",
            PASS if deviation.max() <= tolerance else FAIL,
            f"max |B^T B - I| {deviation.max():.2e} (tolerance {tolerance:g}); "
            f"{int((deviation > tolerance).sum())} cells above (prepare_case orthonormalises in "
            "fibre, sheet, normal order: core/case.py:62-66)",
            numbers,
        ),
        Check(
            "basis_right_handed",
            PASS if left == 0 else FAIL,
            f"{left} cells with det <= 0 (prepare_case flips the normal where det < 0, "
            "core/case.py:67; a flipped input is therefore tolerated but not a contract pass)",
            {"left_handed_or_degenerate": left, "min_det": float(det.min())},
        ),
    ]


def _surfaces(mesh, stage, vessels=None):
    ids, counts = np.unique(mesh.surface_ids, return_counts=True)
    census = {int(a): int(b) for a, b in zip(ids, counts, strict=True)}
    tiers = {
        "solver": SOLVER_SURFACES,
        "valve_disks": tuple(ORIFICE_DISKS),
        "root_lumens": ROOT_SURFACES,
        "vein_caps_right": vessels.vein_caps(lumen=132) if vessels else VEIN_CAPS_RIGHT,
        "vein_caps_left": vessels.vein_caps(lumen=133) if vessels else VEIN_CAPS_LEFT,
    }
    checks = []
    for tier, wanted in tiers.items():
        missing = sorted(set(wanted) - set(census))
        checks.append(
            Check(
                f"surfaces_{tier}_present",
                PASS if not missing else FAIL,
                f"required {list(wanted)}; missing {missing}",
                {"missing": missing, "triangles": {s: census.get(s, 0) for s in wanted}},
            )
        )
    if PAD_FACE in census:
        checks.append(Check("surface_161_pad_face", PASS, f"{census[PAD_FACE]} triangles"))
    elif mesh.pericardial_sac is not None:
        required = {190, 191, 192, 193}
        missing = sorted(required - set(census))
        checks.append(
            Check(
                "pericardial_surfaces",
                FAIL if missing else PASS,
                f"Missing pericardial volume or physical wall surfaces: {missing}",
            )
        )
    elif stage == "case":
        checks.append(
            Check("surface_161_pad_face", FAIL, "stage case needs the pad inner face 161")
        )
    else:
        checks.append(
            Check("surface_161_pad_face", UNKNOWN, "added with the surround pad by a later stage")
        )
    # 2401: right atrial bore walls (the lumen void of the coronary sinus bore), a covered wall
    # on both paths.
    allowed = set(KNOWN_SURFACES) | {BORE_WALL}
    if mesh.pericardial_sac is not None:
        allowed = (allowed - {PAD_FACE}) | {190, 191, 192, 193}
    extra = sorted(set(census) - allowed)
    checks.append(
        Check(
            "surfaces_no_unknown_ids",
            PASS if not extra else FAIL,
            f"ids outside the contract: {extra}",
            {"census": census, "unknown": extra},
        )
    )
    return checks


def _cavities(mesh, index, labels):
    """Closed, oriented, wall/cap structure and volume of the four cavity surfaces."""
    n = index.n
    closed, oriented, volume, connected, structure, owners = {}, {}, {}, {}, {}, {}
    cell_less_all = {}
    for name, (sid, _) in CHAMBERS.items():
        tri = mesh.triangles[mesh.surface_ids == sid]
        if not len(tri):
            for table in (closed, oriented, volume, connected, structure, owners):
                table[name] = None
            continue
        undirected, directed = _edge_table(tri, n)
        edge_counts = np.unique(undirected, return_counts=True)[1]
        bad_edges = int((edge_counts != 2).sum())
        closed[name] = {"edges": len(edge_counts), "not_shared_by_two": bad_edges}
        # coherent winding: every directed edge appears once (its reverse is the other triangle)
        duplicate_directed = int(len(directed) - len(np.unique(directed)))
        oriented[name] = {"duplicate_directed_edges": duplicate_directed}
        volume[name] = _surface_volume(mesh.nodes, tri)
        connected[name] = _components(tri, n)
        found, face = index.find(tri)
        wall, interior, cap = found == 1, found >= 2, found == 0
        cell_less_all[name] = _tri_keys(tri[cap], n)
        # orientation against the owning cell: a cavity normal points out of the cavity,
        # i.e. into the tissue, opposite to the cell's outward face normal
        w = np.flatnonzero(wall)
        cell_face = index.faces[face[w]]
        p, q = mesh.nodes[tri[w]], mesh.nodes[cell_face]
        into = (
            np.einsum(
                "ij,ij->i",
                np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]),
                np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]),
            )
            < 0
        )
        oriented[name]["wall_normal_into_tissue_fraction"] = float(into.mean()) if len(w) else None
        owner_labels = labels[index.owner[face[w]]]
        allowed = WALL_OWNERS[sid]
        owners[name] = {
            "owner_label_census": {
                int(a): int(b)
                for a, b in zip(*np.unique(owner_labels, return_counts=True), strict=True)
            },
            "owner_labels_outside_allowed": int((~np.isin(owner_labels, list(allowed))).sum()),
            "allowed": sorted(allowed),
        }
        structure[name] = {
            "triangles": len(tri),
            "wall_on_boundary": int(wall.sum()),
            "inside_tissue_two_cells": int(interior.sum()),
            "cell_less_caps": int(cap.sum()),
        }
    present = [name for name in CHAMBERS if closed.get(name) is not None]
    missing = [name for name in CHAMBERS if closed.get(name) is None]
    miss = f"; no surface for {missing}" if missing else ""

    def status(ok):
        if not ok:
            return FAIL
        return PASS if present and not missing else UNKNOWN

    checks = [
        Check(
            "cavity_surfaces_closed",
            status(all(closed[c]["not_shared_by_two"] == 0 for c in present)),
            "every edge shared by exactly two triangles (core/case.py leaves this to "
            "mechanics/boundary.py:cavity_volumes, which sums signed triangle volumes)" + miss,
            closed,
        ),
        Check(
            "cavity_surfaces_oriented",
            status(
                all(
                    oriented[c]["duplicate_directed_edges"] == 0
                    and oriented[c]["wall_normal_into_tissue_fraction"] in (1.0, None)
                    for c in present
                )
            ),
            "coherent winding, normal out of the cavity (into the tissue) on all wall triangles; "
            "pressure_force (mechanics/boundary.py:27-35) and cavity_volumes (boundary.py:16-24) "
            "use the stored orientation" + miss,
            oriented,
        ),
        Check(
            "cavity_surfaces_connected",
            status(all(connected[c] == 1 for c in present)),
            "one connected boundary per chamber (flow/coarse_flow_geometry.py:_closed_oriented)"
            + miss,
            connected,
        ),
        Check(
            "cavity_volumes_positive",
            status(all(volume[c] > 0 for c in present)),
            "divergence-theorem volume (ml): "
            + ", ".join(f"{c} {volume[c] * 1e6:.1f}" for c in present)
            + miss,
            {c: None if volume[c] is None else volume[c] * 1e6 for c in volume},
        ),
        Check(
            "cavity_wall_on_mesh_boundary",
            status(all(structure[c]["inside_tissue_two_cells"] == 0 for c in present)),
            "wall triangles are boundary faces of exactly one cell; none inside the tissue; the "
            "remaining triangles are cell-less caps" + miss,
            structure,
        ),
        Check(
            "cavity_wall_owner_labels",
            status(all(owners[c]["owner_labels_outside_allowed"] == 0 for c in present)),
            "labels of the cells owning each chamber's wall triangles lie in the allowed set "
            "(left side: flow/coarse_flow_geometry.py ORIFICE_WALL_OWNERS)" + miss,
            owners,
        ),
    ]
    return checks, cell_less_all


def _caps(mesh, index, cell_less):
    """Cap surfaces are cell-less, cover exactly the cell-less cavity triangles, one disk each."""
    n = index.n
    present = [s for s in CAP_SURFACES if (mesh.surface_ids == s).any()]
    if not present or not cell_less:
        return [Check("cap_surfaces", UNKNOWN, "no cap surfaces or no cavity surfaces to compare")]
    sets, numbers, bad = {}, {}, []
    cavity_sets = {
        cav: set(_tri_keys(mesh.triangles[mesh.surface_ids == cav], n).tolist())
        for cav in CAVITY_SURFACES
    }
    for sid in present:
        tri = mesh.triangles[mesh.surface_ids == sid]
        found, _ = index.find(tri)
        edge_u, _ = _edge_table(tri, n)
        _, count = np.unique(edge_u, return_counts=True)
        boundary_edges = int((count == 1).sum())
        vertices = len(np.unique(tri))
        euler = vertices - len(count) + len(tri)
        pieces = _components(tri, n)
        sets[sid] = set(_tri_keys(tri, n).tolist())
        numbers[sid] = {
            "triangles": len(tri),
            "faces_of_cells": int((found > 0).sum()),
            "pieces": pieces,
            "euler_characteristic": int(euler),
            "boundary_edges": boundary_edges,
            "cavities": [
                CHAMBERS_BY_SURFACE[c] for c in CAVITY_SURFACES if sets[sid] & cavity_sets[c]
            ],
        }
        disks = pieces if sid in (CORONARY_VENOUS_APERTURES, OSTIUM_CAP) else 1
        if (found > 0).any() or pieces != disks or euler != disks:
            bad.append(sid)
    checks = [
        Check(
            "cap_surfaces_cell_less_disks",
            PASS if not bad else FAIL,
            "every cap triangle is no face of a cell; each cap is one topological disk "
            "(right_valve_templates.py:disk_rim -> flow/coarse_flow_geometry.py:_rim); "
            f"offending {bad}",
            numbers,
        )
    ]
    listed = {}
    for name, keys in cell_less.items():
        for k in keys.tolist():
            listed.setdefault(k, set()).add(name)
    covered = set().union(*sets.values())
    orphan_caps = sorted(set(listed) - covered)
    cap_outside = sorted(
        k for sid, s in sets.items() if CAP_CAVITIES[sid] for k in s if k not in listed
    )
    membership = {}
    wrong = []
    for sid in present:
        have = sorted(CHAMBERS_BY_SURFACE[c] for c in CAVITY_SURFACES if sets[sid] & cavity_sets[c])
        expected = sorted(CHAMBERS_BY_SURFACE[c] for c in CAP_CAVITIES[sid])
        membership[sid] = {"in_cavities": have, "expected": expected}
        if have != expected:
            wrong.append(sid)
    checks.append(
        Check(
            "cap_surfaces_cover_cavity_openings",
            PASS if not (orphan_caps or cap_outside or wrong) else FAIL,
            f"cell-less cavity triangles in no cap surface {len(orphan_caps)}; cap triangles in no "
            f"cavity {len(cap_outside)}; caps listed in the wrong chambers {wrong}",
            {
                "membership": membership,
                "orphans": len(orphan_caps),
                "cap_outside_cavity": len(cap_outside),
            },
        )
    )
    return checks


CHAMBERS_BY_SURFACE = {sid: name for name, (sid, _) in CHAMBERS.items()}


def _arterial_lumens(mesh, index):
    n = index.n
    results, ok = {}, True
    for name, ids in ARTERIAL_LUMENS.items():
        if not all((mesh.surface_ids == s).any() for s in ids):
            results[name] = None
            continue
        tri = mesh.triangles[np.isin(mesh.surface_ids, ids + ARTERIAL_LUMEN_PORTS[name])]
        # the valve-side disk is wound as a cavity cap; closed means two triangles per edge
        undirected, _ = _edge_table(tri, n)
        _, count = np.unique(undirected, return_counts=True)
        results[name] = {"open_edges": int((count != 2).sum())}
        ok &= results[name]["open_edges"] == 0
    if all(v is None for v in results.values()):
        return Check("arterial_lumens_closed", UNKNOWN, "no root lumen surfaces", results)
    return Check(
        "arterial_lumens_closed",
        PASS if ok and None not in results.values() else (FAIL if not ok else UNKNOWN),
        "wall + valve-side disk + outlet of each arterial lumen close one volume "
        "(imaging/native_arterial_lumens.py:62-85 takes lateral, proximal and distal "
        "surfaces as one lumen; valves/root_binding.py:33,232 needs 175)",
        results,
    )


STUB_WALL_MAX_MM = 40.0  # an id-less region reaches at most this far from a vein-cap node


def _face_areas(nodes, faces):
    p = nodes[faces]
    return np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2


def _stub_wall_faces(mesh, index, free):
    """Id-less outer myocardial faces that belong to a vein-stub wall, derived from the caps.

    root12's 160 leaves the stub walls out (its nearest 160 face is 2.4-6.4 mm from every cap rim)
    because a 15 mm pad layer cannot wrap a tube. A face counts as stub wall when it is id-less,
    reaches a vein-cap node (181-186) through edge-adjacent id-less faces, and lies within
    ``STUB_WALL_MAX_MM`` of a cap node. No builder flag is read."""
    result = np.zeros(len(free), bool)
    caps = mesh.triangles[np.isin(mesh.surface_ids, VEIN_CAPS)]
    ids = np.flatnonzero(free)
    if not len(caps) or not len(ids):
        return result
    faces = index.faces[ids]
    cap_nodes = np.unique(caps)
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    owner = np.tile(np.arange(len(ids)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    same = (edges[1:] == edges[:-1]).all(1)
    graph = sparse.coo_matrix(
        (np.ones(int(same.sum())), (owner[:-1][same], owner[1:][same])), shape=(len(ids),) * 2
    )
    _, component = csgraph.connected_components(graph, directed=False)
    touches = np.isin(faces, cap_nodes).any(1)
    reach = np.isin(component, np.unique(component[touches]))
    centre = mesh.nodes[faces].mean(1)
    near = cKDTree(mesh.nodes[cap_nodes]).query(centre)[0] <= STUB_WALL_MAX_MM * 1e-3
    result[ids[reach & near]] = True
    return result


def _epicardium(mesh, index, labels, max_uncovered):
    n = index.n
    tri160 = mesh.triangles[mesh.surface_ids == EPICARDIUM]
    if not len(tri160):
        return [
            Check("epicardium_on_myocardium", UNKNOWN, "no surface 160"),
            Check("epicardium_covers_outer_myocardium", UNKNOWN, "no surface 160"),
        ]
    found, face = index.find(tri160)
    wall = found == 1
    if mesh.pericardial_sac is not None or (labels == FAT).any():
        # A 160 face that is also a face of a fat cell is shared by the myocardial cell and the
        # fat cell (found == 2): it is the myocardial wall, owned by the myocardial cell.
        paired = np.flatnonzero(found == 2)
        first = np.searchsorted(index.sorted, _tri_keys(tri160[paired], n))
        matches = index.order[first[:, None] + np.arange(2)]
        owners = labels[index.owner[matches]]
        interfaces = (owners == FAT).any(axis=1) & np.isin(owners, MYOCARDIUM).any(axis=1)
        valid = paired[interfaces]
        face[valid] = matches[interfaces][np.isin(owners[interfaces], MYOCARDIUM)]
        wall[valid] = True
    owner = labels[index.owner[face[wall]]]
    q = mesh.nodes[index.faces[face[wall]]]
    p = mesh.nodes[tri160[wall]]
    outward = (
        np.einsum(
            "ij,ij->i",
            np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]),
            np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]),
        )
        > 0
    )
    myo = np.isin(owner, MYOCARDIUM)
    undirected, _ = _edge_table(tri160, n)
    _, count = np.unique(undirected, return_counts=True)
    first = Check(
        "epicardium_on_myocardium",
        PASS if wall.all() and myo.all() and outward.all() else FAIL,
        f"{int((~wall).sum())} of {len(tri160)} triangles not boundary faces; "
        f"{int((~myo).sum())} owned by non-myocardial cells; outward-facing fraction "
        f"{outward.mean():.4f} (160 is the contact master; boundary.py:_valid needs master and "
        "slave normals on the same side, coupled.py:235)",
        {
            "triangles": len(tri160),
            "not_boundary_faces": int((~wall).sum()),
            "owner_census": {
                int(a): int(b) for a, b in zip(*np.unique(owner, return_counts=True), strict=True)
            },
            "outward_fraction": float(outward.mean()),
            "boundary_edges": int((count == 1).sum()),
        },
    )
    covered = np.zeros(len(index.faces), bool)
    covered_tags = (*CAVITY_SURFACES, EPICARDIUM, BORE_WALL, OSTIUM_WALL)
    if mesh.pericardial_sac is not None:
        covered_tags += (193,)
    for sid in covered_tags:
        t = mesh.triangles[mesh.surface_ids == sid]
        if len(t):
            f, fi = index.find(t)
            covered[fi[f == 1]] = True
    outer = index.boundary & np.isin(labels[index.owner], MYOCARDIUM)
    free = outer & ~covered
    # An atrial cuff can meet a passive continuation, so the path from the distal
    # cap to its id-less myocardial cuff can run along the passive outer wall.
    # Named arterial and valve surfaces do not join this path.
    marked = np.zeros(len(index.faces), dtype=bool)
    found, face = index.find(mesh.triangles)
    marked[face[found == 1]] = True
    passive_outer = index.boundary & (labels[index.owner] == 40) & ~marked
    stub = _stub_wall_faces(mesh, index, free | passive_outer)
    outside = free & ~stub
    fraction = float(outside.sum() / max(outer.sum(), 1))
    by_label = {
        int(a): int(b)
        for a, b in zip(*np.unique(labels[index.owner[outside]], return_counts=True), strict=True)
    }
    face_area = _face_areas(mesh.nodes, index.faces)
    second = Check(
        "epicardium_covers_outer_myocardium",
        PASS if fraction <= max_uncovered else FAIL,
        f"{int(outside.sum())} of {int(outer.sum())} myocardial boundary faces are in neither a "
        f"cavity surface nor 160 and not on a vein stub wall (fraction {fraction:.4f}, limit "
        f"{max_uncovered:g}); {int((free & stub).sum())} id-less faces "
        f"({face_area[free & stub].sum() * 1e4:.1f} cm2) are stub walls and allowed, "
        f"{int(outside.sum())} ({face_area[outside].sum() * 1e4:.1f} cm2) are not; id-less faces "
        "carry no contact and no pressure",
        {
            "myocardial_boundary_faces": int(outer.sum()),
            "uncovered_total": int(free.sum()),
            "uncovered": int(outside.sum()),
            "uncovered_fraction": fraction,
            "uncovered_by_label": by_label,
            "id_less_on_stub_walls": int((free & stub).sum()),
            "id_less_area_cm2": {
                "stub_walls_allowed": float(face_area[free & stub].sum() * 1e4),
                "elsewhere": float(face_area[outside].sum() * 1e4),
            },
            "limit": max_uncovered,
        },
    )
    return [first, second]


def _boundary_census(mesh, index, labels):
    assigned = np.zeros(len(index.faces), bool)
    per_surface = {}
    for sid in np.unique(mesh.surface_ids):
        f, fi = index.find(mesh.triangles[mesh.surface_ids == sid])
        assigned[fi[f == 1]] = True
        per_surface[int(sid)] = int((f == 1).sum())
    free = index.boundary & ~assigned
    return Check(
        "boundary_face_census",
        INFO,
        f"{int(index.boundary.sum())} mesh boundary faces, {int(free.sum())} in no surface",
        {
            "boundary_faces": int(index.boundary.sum()),
            "in_no_surface": int(free.sum()),
            "free_by_owner_label": {
                int(a): int(b)
                for a, b in zip(
                    *np.unique(labels[index.owner[free]], return_counts=True), strict=True
                )
            },
            "boundary_triangles_by_surface": per_surface,
        },
    )


def _components_check(mesh, index, labels):
    surround_labels = (43,) if mesh.pericardial_sac is not None else PAD_LABELS
    heart = ~np.isin(labels, surround_labels)
    pieces = _cell_components(mesh.cells, heart, index)
    everything = _cell_components(mesh.cells, np.ones(len(labels), bool), index)
    surround = _cell_components(mesh.cells, ~heart, index) if (~heart).any() else 0
    name = "sac" if mesh.pericardial_sac is not None else "pad"
    return Check(
        "heart_single_component",
        PASS if pieces == 1 else FAIL,
        f"Heart has {pieces} face-connected component(s), {name} has {surround}, "
        f"and the full mesh has {everything}",
        {"heart_pieces": pieces, "all_cells_pieces": everything, f"{name}_pieces": surround},
    )


def _rings(mesh, index, labels, main_fraction=0.98):
    n = index.n
    results, ok = {}, True
    for label, (valve, disk, surfaces) in RINGS.items():
        selected = labels == label
        if not selected.any():
            results[valve] = None
            continue
        pieces, sizes = _cell_components(mesh.cells, selected, index, sizes=True)
        main = float(sizes.max() / sizes.sum())
        on = {}
        owned = np.flatnonzero(index.boundary & selected[index.owner])
        keys = _tri_keys(index.faces[owned], n)
        for sid in surfaces:
            t = mesh.triangles[mesh.surface_ids == sid]
            on[sid] = int(np.isin(keys, _tri_keys(t, n)).sum()) if len(t) else 0
        rim_in_ring = rim_in_ring_only = None
        t = mesh.triangles[mesh.surface_ids == disk]
        if len(t):
            u, _ = _edge_table(t, n)
            uu, c = np.unique(u, return_counts=True)
            rim = np.unique(np.stack([uu[c == 1] // n, uu[c == 1] % n]))
            ring_nodes = np.unique(mesh.cells[selected])
            rim_in_ring_only = float(np.isin(rim, ring_nodes).mean()) if len(rim) else None
            # atrioventricular hinge cells are the ring plus the myocardium touching the rim
            # (valves/right_valve_templates.py:annulus_cells); semilunar rings alone
            if valve in ("tricuspid", "mitral"):
                myocardium = (30, 31, 32) if valve == "tricuspid" else (30, 31, 33)
                ring_nodes = np.union1d(
                    ring_nodes, np.unique(mesh.cells[np.isin(labels, myocardium)])
                )
            rim_in_ring = float(np.isin(rim, ring_nodes).mean()) if len(rim) else None
        results[valve] = {
            "label": label,
            "cells": int(selected.sum()),
            "face_connected_pieces": pieces,
            "main_piece_fraction": main,
            "stray_cells": int(sizes.sum() - sizes.max()),
            "boundary_faces_on_required_surfaces": on,
            "disk_rim_nodes_in_hinge_cells": rim_in_ring,
            "disk_rim_nodes_in_ring_label": rim_in_ring_only,
        }
        ok &= main >= main_fraction and all(v > 0 for v in on.values()) and rim_in_ring == 1.0
    if all(v is None for v in results.values()):
        return Check("valve_rings", UNKNOWN, "no ring labels 34-37", results)
    missing = [v for v, r in results.items() if r is None]
    return Check(
        "valve_rings",
        PASS if ok and not missing else FAIL,
        f"one face-connected piece holds at least {main_fraction:g} of each ring (stray cells are "
        "reported), the ring borders its two chambers (or chamber and root "
        "lumen) and carries the rim of its orifice disk (valves/right_valve_templates.py:"
        f"annulus_cells, native_frame); missing rings {missing}",
        results,
    )


def _orifice_geometry(mesh, index):
    """Diameter and planarity of each orifice rim (native_frame fits a plane to the rim by SVD)."""
    n = index.n
    out = {}
    for sid, valve in ORIFICE_DISKS.items():
        t = mesh.triangles[mesh.surface_ids == sid]
        if not len(t):
            continue
        p = mesh.nodes[t]
        area = float(
            np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2
        )
        u, _ = _edge_table(t, n)
        uu, c = np.unique(u, return_counts=True)
        rim = np.unique(np.stack([uu[c == 1] // n, uu[c == 1] % n]))
        x = mesh.nodes[rim]
        s = np.linalg.svd(x - x.mean(0), compute_uv=False)
        out[valve] = {
            "surface": sid,
            "area_mm2": area * 1e6,
            "equivalent_diameter_mm": float(2 * math.sqrt(area / math.pi) * 1e3),
            "rim_nodes": len(rim),
            "rim_planarity_s3_over_s1": float(s[2] / s[0]),
        }
    if not out:
        return Check("orifice_geometry", UNKNOWN, "no orifice disks")
    return Check(
        "orifice_geometry",
        INFO,
        ", ".join(f"{v} {d['equivalent_diameter_mm']:.1f} mm" for v, d in out.items()),
        out,
    )


def _thickness(mesh, index, labels, bounds_mm, seed=0, per_triangle=12):
    """Distance from epicardial faces to the chamber's endocardium and V / A thickness."""
    tri160 = mesh.triangles[mesh.surface_ids == EPICARDIUM]
    result = {}
    volume = np.abs(signed_tet_volumes(mesh.nodes, mesh.cells))
    rng = np.random.default_rng(seed)
    bad = []
    for name, (sid, label) in CHAMBERS.items():
        wall = mesh.triangles[mesh.surface_ids == sid]
        if not len(wall) or not (labels == label).any():
            result[name] = None
            continue
        found, face = index.find(wall)
        wall = wall[found == 1]
        own = labels[index.owner[face[found == 1]]]
        area = (
            np.linalg.norm(
                np.cross(
                    mesh.nodes[wall[:, 1]] - mesh.nodes[wall[:, 0]],
                    mesh.nodes[wall[:, 2]] - mesh.nodes[wall[:, 0]],
                ),
                axis=1,
            )
            / 2
        )
        myocardial_area = area[own == label].sum()
        entry = {
            "myocardium_volume_ml": float(volume[labels == label].sum() * 1e6),
            "endocardial_area_cm2": float(myocardial_area * 1e4),
            "mean_thickness_mm_volume_over_area": float(
                volume[labels == label].sum() / myocardial_area * 1e3
            )
            if myocardial_area > 0
            else None,
        }
        if len(tri160):
            f, fi = index.find(tri160)
            sel = (f == 1) & (labels[index.owner[np.maximum(fi, 0)]] == label)
            if sel.any():
                w = rng.dirichlet([1, 1, 1], (len(wall), per_triangle))
                samples = (w[..., None] * mesh.nodes[wall][:, None]).sum(2).reshape(-1, 3)
                samples = np.vstack([samples, mesh.nodes[np.unique(wall)]])
                centroid = mesh.nodes[tri160[sel]].mean(1)
                d = cKDTree(samples).query(centroid)[0] * 1e3
                entry["epicardium_to_endocardium_mm"] = _percentiles(d, (0, 5, 50, 95, 100))
                entry["epicardial_faces"] = int(sel.sum())
        result[name] = entry
        m = entry["mean_thickness_mm_volume_over_area"]
        if m is None or not bounds_mm[0] <= m <= bounds_mm[1]:
            bad.append(name)
    if all(v is None for v in result.values()):
        return Check("wall_thickness", UNKNOWN, "no chamber surfaces/myocardium labels")
    message = ", ".join(
        f"{k} {v['mean_thickness_mm_volume_over_area']:.1f} mm (V/A)"
        for k, v in result.items()
        if v and v["mean_thickness_mm_volume_over_area"] is not None
    )
    return Check(
        "wall_thickness",
        PASS if not bad and None not in result.values() else (FAIL if bad else UNKNOWN),
        f"{message}; plausibility bounds {bounds_mm[0]}-{bounds_mm[1]} mm on the V/A thickness; "
        f"outside {bad}",
        result,
    )


def _mesh_size(mesh):
    edges = np.sort(mesh.cells[:, EDGES].reshape(-1, 2), axis=1)
    edges = np.unique(edges[:, 0].astype(np.int64) * len(mesh.nodes) + edges[:, 1])
    a, b = edges // len(mesh.nodes), edges % len(mesh.nodes)
    length = np.linalg.norm(mesh.nodes[a] - mesh.nodes[b], axis=1) * 1e3
    return Check(
        "mesh_size",
        INFO,
        f"{len(mesh.nodes)} nodes, {len(mesh.cells)} cells, {len(edges)} edges; edge length "
        f"{length.min():.2f}/{np.median(length):.2f}/{length.max():.2f} mm (min/median/max)",
        {
            "nodes": len(mesh.nodes),
            "cells": len(mesh.cells),
            "edges": len(edges),
            "edge_length_mm": _percentiles(length),
            "bounding_box_min_m": mesh.nodes.min(0),
            "bounding_box_max_m": mesh.nodes.max(0),
        },
    )


def _ventricular_coordinates(mesh, index, labels):
    """The geometry ``electrical/activation.py:VentricularCoordinates`` (l.44-70) derives."""
    lv = mesh.triangles[mesh.surface_ids == 131]
    rv = mesh.triangles[mesh.surface_ids == 130]
    if not len(lv) or not len(rv) or not (labels == 37).any():
        return Check("ventricular_coordinates", UNKNOWN, "needs surfaces 130/131 and label 37")
    x = mesh.nodes * 1e3
    mitral = x[np.unique(mesh.cells[labels == 37])].mean(0)
    cavity_lv, cavity_rv = x[np.unique(lv)], x[np.unique(rv)]
    apex = cavity_lv[np.argmax(np.linalg.norm(cavity_lv - mitral, axis=1))]
    length = float(np.linalg.norm(mitral - apex))
    axis = (mitral - apex) / length
    septal = cavity_rv.mean(0) - apex
    septal -= (septal @ axis) * axis
    perpendicular = float(np.linalg.norm(septal))
    ok = 40.0 <= length <= 200.0 and perpendicular > 1.0
    return Check(
        "ventricular_coordinates",
        PASS if ok else FAIL,
        "LV long axis (apex = LV cavity node farthest from the label-37 centroid) "
        f"{length:.1f} mm; RV offset perpendicular to the axis {perpendicular:.1f} mm; "
        "plausibility 40-200 mm and > 1 mm (stimulation and conduction placement need a "
        "defined apex, axis and septal direction)",
        {
            "long_axis_mm": length,
            "apex_mm": apex,
            "mitral_centroid_mm": mitral,
            "septal_offset_mm": perpendicular,
        },
    )


def _fixed_nodes(mesh, stage, vessels=None):
    n = len(mesh.nodes)
    ends = mesh.vessel_end_nodes
    if mesh.markers is None and ends is None:
        return Check(
            "fixed_nodes",
            UNKNOWN,
            "no node markers and no vessel_end_nodes given (the TetGen node file's 5th column)",
        )
    if mesh.markers is None:
        m = np.zeros(n, np.int64)
        ends = np.asarray(ends, dtype=np.int64)
        if len(ends) and (ends.min() < 0 or ends.max() >= n):
            return Check("fixed_nodes", FAIL, "vessel_end_nodes outside the node range")
        m[ends] = 7
    else:
        m = np.asarray(mesh.markers).astype(np.int64)
    fixed = (m & 7) != 0
    other = int((m & ~7).astype(bool).sum())
    # pressure loads on fixed nodes are masked (mechanics/boundary.py:27-35) and carried by the
    # reaction; fixed rim nodes of a vein cap lie on the cavity surface, so this is reported only
    on_cavity = np.zeros(n, bool)
    for sid in CAVITY_SURFACES:
        on_cavity[mesh.triangles[mesh.surface_ids == sid].ravel()] = True
    numbers = {
        "fixed_nodes": int(fixed.sum()),
        "from_vessel_end_nodes_only": mesh.markers is None,
        "fixed_on_cavity_surfaces": int((fixed & on_cavity).sum()),
        "marker_values": {
            int(a): int(b) for a, b in zip(*np.unique(m, return_counts=True), strict=True)
        },
        "nodes_with_unused_marker_bits": other,
    }
    ok = fixed.sum() >= 3 if stage == "case" else True
    if stage == "case":
        status = PASS if ok else FAIL
    else:
        status = FAIL if not ok else (PASS if fixed.any() else UNKNOWN)
    message = (
        f"{int(fixed.sum())} nodes with fixed degrees of freedom (core/case.py:154 reads bits "
        f"1, 2, 4), {numbers['fixed_on_cavity_surfaces']} of them on a cavity surface"
        + ("" if stage == "case" or fixed.any() else "; none yet: set by the pad/vessel-end stage")
    )
    if mesh.vessel_end_nodes is not None and len(mesh.vessel_end_nodes):
        bad = _vessel_end_violations(mesh, vessels)
        numbers["vessel_end_nodes_rule"] = bad
        if bad["non_vessel"] or bad["not_on_end"]:
            status = FAIL
            message += (
                f"; vessel_end_nodes break the distal-end rule: {bad['non_vessel']} with a "
                f"non-vessel cell attached, {bad['not_on_end']} not on a stub end "
                f"(largest clusters: {bad['clusters'][:5]})"
            )
    return Check("fixed_nodes", status, message, numbers)


def _vessel_end_violations(mesh, vessels=None):
    """``vessel_end_nodes`` that break the rule of ``build.distal_vessel_end_nodes``: a node with
    any cell other than passive vessel wall (label 40) attached, or a vessel-wall node on no stub
    end (neither a cap's terminal cross-section nor a closed dome end). Counts and clusters
    (count, center and extent in mm, attached labels) of the offenders."""
    from cardioforger.components.ct_mesh import build as B

    x = np.asarray(mesh.nodes, float) * 1e3
    ends = np.unique(np.asarray(mesh.vessel_end_nodes, np.int64))
    vessel = B.vessel_only_nodes(len(x), mesh.cells, mesh.labels)[ends]
    clo = np.zeros(len(mesh.triangles), bool)  # cap closure copies carry the lumen id
    cap = B.terminal_section_cap(
        x,
        mesh.triangles,
        mesh.surface_ids,
        clo,
        ends,
        vessels.end_cap_ids if vessels else B.END_CAP_IDS,
    )
    off = vessel & (cap < 0)
    dome = np.zeros(len(ends), bool)
    if off.any():
        dome[off] = B.closed_end_nodes(x, mesh.cells, ends[off])
    not_on_end = vessel & (cap < 0) & ~dome
    bad = ends[~vessel | not_on_end]
    clusters = []
    if len(bad):
        pairs = cKDTree(x[bad]).query_pairs(6.0, output_type="ndarray")
        g = sparse.coo_matrix(
            (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])) if len(pairs) else ([], ([], [])),
            shape=(len(bad),) * 2,
        )
        _k, comp = csgraph.connected_components(g, directed=False)
        cells = np.asarray(mesh.cells, np.int64)
        for k in np.unique(comp):
            p = bad[comp == k]
            att = np.isin(cells, p).any(1)
            clusters.append(
                {
                    "nodes": len(p),
                    "centre_mm": np.round(x[p].mean(0), 1).tolist(),
                    "extent_mm": np.round(x[p].max(0) - x[p].min(0), 1).tolist(),
                    "labels": sorted(int(v) for v in np.unique(np.asarray(mesh.labels)[att])),
                }
            )
        clusters.sort(key=lambda c: -c["nodes"])
    return {
        "checked": len(ends),
        "non_vessel": int((~vessel).sum()),
        "not_on_end": int(not_on_end.sum()),
        "on_cap_end": int((vessel & (cap >= 0)).sum()),
        "on_closed_end": int((vessel & dome).sum()),
        "clusters": clusters,
    }


def _surface_overlaps(mesh, index):
    """Triangles listed twice in a surface, or shared by surfaces that may not share them.

    Allowed sharing: a cap with the cavities that list it (``CAP_CAVITIES``) and the two
    atrioventricular cavity pairs (130/132, 131/133), as in main-root12.
    """
    n = index.n
    keys = _tri_keys(mesh.triangles, n)
    ids = sorted(int(s) for s in np.unique(mesh.surface_ids))
    sets = {s: keys[mesh.surface_ids == s] for s in ids}
    duplicates = {
        s: int(len(k) - len(np.unique(k))) for s, k in sets.items() if len(k) != len(np.unique(k))
    }
    allowed = {(130, 132), (131, 133)}
    allowed |= {tuple(sorted((cap, cav))) for cap, cavs in CAP_CAVITIES.items() for cav in cavs}
    if mesh.pericardial_sac is not None:
        # The two volume sheets duplicate their physical walls, and share reflection caps.
        # 160 names the pre-existing myocardial exterior covered by the heart envelope.
        allowed |= {(190, 192), (191, 193), (190, 191), (160, 191), (160, 193)}
    unexpected = {}
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            shared = len(np.intersect1d(sets[a], sets[b]))
            if shared and (a, b) not in allowed:
                unexpected[f"{a}/{b}"] = shared
    return Check(
        "surface_overlaps",
        PASS if not duplicates and not unexpected else FAIL,
        f"triangles repeated within a surface {duplicates}; triangles shared by surfaces that "
        f"may not share them {unexpected}",
        {"duplicates": duplicates, "unexpected_shared": unexpected},
    )


REINFLATION_P99_MAX_MM = 0.01  # the solver's start-up fails above ~0.1 / 0.5 mm (p99 / max)
REINFLATION_MAX_MM = 0.05


def _states(mesh):
    if mesh.unloaded is None or mesh.inflated is None:
        return Check(
            "reference_states",
            UNKNOWN,
            "no unloaded/inflated states: LoadUnloadedState must be switched off in the settings "
            "(core/case.py:77) and the solver starts from the mesh geometry",
        )
    numbers = {}
    ok = True
    for key in ("unloaded", "inflated"):
        x = getattr(mesh, key)
        bad = int((signed_tet_volumes(x, mesh.cells) <= 0).sum())
        numbers[key] = {
            "nonpositive_cells": bad,
            "shape_ok": x.shape == mesh.nodes.shape,
        }
        ok &= bad == 0 and x.shape == mesh.nodes.shape
    message = (
        "unloaded and inflated states have the node count of the mesh and positive cell volumes "
        "(core/case.py:77-84)"
    )
    record = mesh.unload
    if record is not None:
        numbers["unload"] = record
        good = (
            bool(record.get("converged"))
            and bool(record.get("load_complete", True))
            and record["p99_mm"] <= REINFLATION_P99_MAX_MM
            and record["max_mm"] <= REINFLATION_MAX_MM
            and record["min_det_F_ct_to_unloaded"] > 0
        )
        ok &= good
        message += (
            f"; re-inflation of the unloaded state under the initial pressures returns the CT "
            f"geometry to p99 {record['p99_mm']:.4f} mm (limit {REINFLATION_P99_MAX_MM}), max "
            f"{record['max_mm']:.4f} mm (limit {REINFLATION_MAX_MM}) after "
            f"{record.get('iterations')} iterations, min det F CT to unloaded "
            f"{record['min_det_F_ct_to_unloaded']:.3f}, converged {record.get('converged')}"
        )
    return Check("reference_states", PASS if ok else FAIL, message, numbers)


def _sac_topology(mesh, index, labels):
    from cardioforger.flow.coarse_flow_geometry import _closed_oriented, surface_geometry

    surfaces = {k: mesh.triangles[mesh.surface_ids == k] for k in (190, 191, 192, 193)}
    try:
        volumes = []
        for sid in (190, 191):
            _closed_oriented(surfaces[sid])
            volumes.append(surface_geometry(mesh.nodes, surfaces[sid])["volume_m3"] * 1e6)
        target = mesh.pericardial_sac["baseline_fluid_ml"]
        displacement = mesh.pericardial_sac.get("fixed_coronary_displacement_ml", 0.0)
        if target <= 0 or not np.isclose(
            volumes[0] - volumes[1] - displacement, target, rtol=1e-7, atol=1e-4
        ):
            raise ValueError("Baseline fluid does not match the sealed volume difference")
        counts, matches = index.find(surfaces[192])
        if not (counts == 1).all() or not (labels[index.owner[matches]] == 43).all():
            raise ValueError("Sac wall is not backed by native passive sac cells")
        counts, matches = index.find(surfaces[193])
        heart_nodes = np.unique(mesh.cells[labels != 43])
        if (
            (counts > 1).any()
            or (labels[index.owner[matches[counts == 1]]] == 43).any()
            or not np.isin(surfaces[193], heart_nodes).all()
        ):
            raise ValueError("Heart envelope must move with the heart solid")
        if np.isin(labels, PAD_LABELS).any() or (mesh.surface_ids == PAD_FACE).any():
            raise ValueError("Legacy pad and sealed sac coexist")
        if _cell_components(mesh.cells, labels == 43, index) != 1:
            raise ValueError("The deformable sac is not a single face-connected solid")
        # Reuse the solver's complete oriented reflection cancellation check on the CT geometry.
        from types import SimpleNamespace

        import torch

        from cardioforger.coupling.pericardial_space import PericardialSpace

        case = SimpleNamespace(
            metadata={"pericardial_sac": mesh.pericardial_sac},
            initial_position=None,
            nodes=torch.from_numpy(mesh.nodes),
            surfaces={k: torch.from_numpy(v) for k, v in surfaces.items()},
        )
        space = PericardialSpace(case)
    except (KeyError, ValueError) as error:
        return [Check("sealed_pericardial_geometry", FAIL, str(error))]
    return [
        Check(
            "sealed_pericardial_geometry",
            PASS,
            "Closed pressure volumes and moving solid sac",
            {"baseline_fluid_ml": space.baseline_fluid_ml},
        )
    ]


def _materials(labels, material_labels):
    if material_labels is None:
        return Check(
            "materials_defined", UNKNOWN, "no settings given: Mat_<label> per label unchecked"
        )
    missing = sorted(set(np.unique(labels).tolist()) - set(material_labels))
    return Check(
        "materials_defined",
        PASS if not missing else FAIL,
        f"labels without a Mat_<label> block in the settings (core/case.py:107): {missing}",
        {"missing": missing},
    )


# ----------------------------------------------------------------------------- surround pad
ROOT12_PAD_REFERENCE = {
    "distance_coverage_fraction": 0.980,
    "contact_coverage_area_fraction": 0.970,
    "contact_abs_gap_mm_p50_p95": [0.088, 0.302],
    "slave_to_master_mm_p50_p95": [0.293, 6.564],
    "overlap_into_tissue": {"fraction": 0.0027, "max_depth_mm": 1.065},
    "thickness_mm_p5_p50_p95": [10.63, 14.98, 15.14],
    "height_split_agreement": 0.938,
    "pair_gaps": {"median": 0.09, "p99": 0.52, "p99_9": 4.11, "fraction_above_4mm": 0.00106},
}


def _pad(mesh, labels, legacy):
    """Checks of the surround pad 60/61 with inner face 161 (``pad_checks.measure_pad``)."""
    measures = pad_checks.measure_pad(
        mesh.nodes,
        mesh.cells,
        labels,
        mesh.triangles,
        mesh.surface_ids,
        mesh.markers
        if mesh.markers is not None
        else _markers_from_ends(len(mesh.nodes), mesh.vessel_end_nodes),
        legacy=legacy,
    )
    t = pad_checks.THRESHOLDS
    face, nodes_ = measures["inner_face"], measures["nodes"]
    contact, gap = measures["contact"], measures["surface_gap"]
    overlap, split = measures["overlap"], measures["height_split"]
    ref = ROOT12_PAD_REFERENCE
    checks = []

    def add(name, ok, message, numbers, reference=None):
        checks.append(Check(name, PASS if ok else FAIL, message, numbers, reference))

    add(
        "pad_inner_face",
        face["triangles"] > 0
        and face["single_cell_faces"] == face["triangles"] == face["owned_by_pad_cells"]
        and face["normal_points_into_owner"] == face["triangles"],
        f"{face['triangles']} triangles of 161: {face['single_cell_faces']} are a face of exactly "
        f"one cell, {face['owned_by_pad_cells']} of a pad cell, {face['normal_points_into_owner']} "
        "wound like 160 (normal pointing away from the heart, into the pad cell; "
        "boundary.py contact needs a positive cosine with the 160 normal)",
        face,
    )
    add(
        "pad_nodes_separate",
        nodes_["shared_with_heart"] == 0,
        f"{nodes_['shared_with_heart']} nodes shared by pad and heart cells (the pad touches the "
        f"heart through contact only); {nodes_['pad']} pad nodes",
        nodes_,
    )
    fixed = measures.get("fixed_nodes")
    if fixed is None:
        checks.append(Check("pad_fixed_nodes", UNKNOWN, "no node markers"))
    else:
        add(
            "pad_fixed_nodes",
            fixed["outer_nodes"] > 0
            and fixed["outer_nodes_fixed"] == fixed["outer_nodes"]
            and fixed["inner_face_nodes_fixed"] == 0
            and fixed["other_pad_nodes_fixed"] == 0,
            f"{fixed['outer_nodes_fixed']} of {fixed['outer_nodes']} pad boundary nodes off 161 "
            f"are fixed (main-root12: 736 of 736); fixed on 161: {fixed['inner_face_nodes_fixed']} "
            f"(must be 0), other pad nodes: {fixed['other_pad_nodes_fixed']} (must be 0)",
            fixed,
        )
    depth = overlap["max_depth_m"] * 1e3
    add(
        "pad_heart_overlap",
        depth <= t["overlap_max_depth_mm"]
        and overlap["fraction_inside_heart"] <= t["overlap_max_fraction"],
        f"{overlap['fraction_inside_heart']:.4f} of {overlap['samples']} pad sample points lie "
        f"in a heart cell, deepest {depth:.2f} mm below the epicardium (limits "
        f"{t['overlap_max_fraction']}, {t['overlap_max_depth_mm']} mm; main-root12 "
        f"{ref['overlap_into_tissue']['fraction']}, "
        f"{ref['overlap_into_tissue']['max_depth_mm']} mm "
        "excluding its blood-passage proxies 38/39)",
        overlap,
        ref["overlap_into_tissue"],
    )
    cmed, cp95 = contact["matched_abs_gap_mm_percentiles_50_95"] or (np.nan, np.nan)
    add(
        "pad_contact_gap",
        gap["slave_to_master_mm_percentiles_0_5_50_95_100"][2] <= t["slave_to_master_median_max_mm"]
        and cp95 <= t["contact_abs_gap_p95_max_mm"],
        f"161 centroid to 160 median {gap['slave_to_master_mm_percentiles_0_5_50_95_100'][2]} mm "
        f"(limit {t['slave_to_master_median_max_mm']}; "
        f"root12 {ref['slave_to_master_mm_p50_p95'][0]}), "
        f"95th {gap['slave_to_master_mm_percentiles_0_5_50_95_100'][3]} mm (root12 "
        f"{ref['slave_to_master_mm_p50_p95'][1]}); matched contact points |gap| median {cmed} mm, "
        f"95th {cp95} mm (limit {t['contact_abs_gap_p95_max_mm']}; root12 "
        f"{ref['contact_abs_gap_mm_p50_p95']}); signed along the 160 normal "
        f"{gap['signed_along_master_normal_mm_percentiles_0_5_50_95_100']}",
        {"surface_gap": gap, "contact": contact},
        {"root12": ref},
    )
    pairs = measures["pair_gaps"]
    if pairs.get("pairs"):
        ref_pairs = ref["pair_gaps"]
        add(
            "pad_pair_gaps",
            not pad_checks.pair_gap_exceeded(pairs),
            f"gap along the master normal of the {pairs['pairs']} contact pairs the solver starts "
            f"with (first accepted slave, master faces with a fixed node dropped, minimum cosine "
            f"{pairs['minimum_cosine']}): |gap| median {pairs['abs_gap_mm_median']:.2f} mm "
            f"(limit {t['pair_gap_median_max_mm']}; root12 {ref_pairs['median']}), p99 "
            f"{pairs['abs_gap_mm_p99']:.2f} ({t['pair_gap_p99_max_mm']}; {ref_pairs['p99']}), "
            f"p99.9 {pairs['abs_gap_mm_p99_9']:.2f} ({t['pair_gap_p99_9_max_mm']}; "
            f"{ref_pairs['p99_9']}), max {pairs['abs_gap_mm_max']:.2f}; "
            f"{pairs['pairs_above_4mm']} pairs above 4 mm = {pairs['fraction_above_4mm']:.5f} "
            f"(limit {t['pair_fraction_above_4mm_max']}; "
            f"root12 {ref_pairs['fraction_above_4mm']}). "
            "Pairs of several mm made the start-up contact solve diverge; a pad face must "
            "either hug 160 or be absent",
            pairs,
            {"root12": ref_pairs},
        )
    add(
        "pad_contact_coverage",
        measures["distance_coverage_fraction"] >= t["distance_coverage_min"]
        and contact["coverage_area_fraction"] >= t["contact_coverage_min"],
        f"{measures['distance_coverage_fraction']:.3f} of the area of the "
        f"{measures['master_faces']} epicardial faces of cells 30-33 lies within 8 mm of a 161 "
        "face (limit "
        f"{t['distance_coverage_min']}; root12 {ref['distance_coverage_fraction']}); "
        f"{contact['coverage_area_fraction']:.3f} of its contact quadrature points find a slave "
        f"(boundary.py:_valid criterion; limit {t['contact_coverage_min']}; root12 "
        f"{ref['contact_coverage_area_fraction']}); with all of 160 "
        f"{measures['contact_all_160']['coverage_area_fraction']:.3f}",
        {
            "distance_coverage_fraction": measures["distance_coverage_fraction"],
            "contact": contact,
            "contact_all_160": measures["contact_all_160"],
            "master_faces": measures["master_faces"],
            "master_faces_all_160": measures["master_faces_all_160"],
        },
        {"root12": ref},
    )
    zones = measures["contact_zones"]
    if zones["coverage_outside_zones"] is not None:
        checks.append(
            Check(
                "pad_contact_coverage_zones",
                INFO,
                f"contact coverage outside the vein-stub and vessel-root zones "
                f"({zones['zone_mm']:.0f} mm of a cap node or a cell of label 40) "
                f"{zones['coverage_outside_zones']:.3f} on "
                f"{zones['area_cm2']['outside_zones']:.0f} cm2; stub zone "
                f"{zones['coverage_stub_zone']} on {zones['area_cm2']['stub_zone']:.0f} cm2, "
                f"root zone {zones['coverage_root_zone']} on "
                f"{zones['area_cm2']['root_zone']:.0f} cm2 "
                "(main-root12: outside 1.000, roots 0.35, no stub wall in 160); a proposal for a "
                "per-region criterion, not applied: the limit stays on the full coverage",
                zones,
                {"root12_outside_zones": 1.0},
            )
        )
    checks.append(
        Check(
            "pad_thickness",
            INFO,
            f"thickness (161 centroid to the nearest outer face) mm p5/p50/p95/max "
            f"{measures['thickness_mm_percentiles_5_50_95_100']} (main-root12 "
            f"{ref['thickness_mm_p5_p50_p95']}, design value 15 mm)",
            {
                "thickness_mm_percentiles_5_50_95_100": measures[
                    "thickness_mm_percentiles_5_50_95_100"
                ]
            },
            {"root12": ref["thickness_mm_p5_p50_p95"]},
        )
    )
    if "agreement_fraction" in split:
        add(
            "pad_height_split",
            split["agreement_fraction"] >= t["height_split_min_agreement"],
            f"{split['agreement_fraction']:.3f} of the 161 faces have label 60 above and 61 below "
            f"0.5 of the apex-mitral axis (limit {t['height_split_min_agreement']}; main-root12 "
            f"{ref['height_split_agreement']}, its split is not exactly a plane)",
            split,
        )
    else:
        checks.append(Check("pad_height_split", UNKNOWN, split["unavailable"]))
    return checks


def _markers_from_ends(n, ends):
    if ends is None:
        return None
    m = np.zeros(n, np.int64)
    m[np.asarray(ends, dtype=np.int64)] = 7
    return m


# ----------------------------------------------------------------------------- source frame
# The production entry points assume the Karlsruhe source frame x = patient left, y = posterior,
# z = superior: ``electrical/activation.py:76`` flips its angle sign for ``across[1] > 0``,
# ``ecg/config.py:77`` puts the chest at -y. The check measures the orientation from the mesh.
FRAME_MARGIN_MM = 5.0
FRAME_MIN_AXIS_Z = 0.1


def _source_frame(mesh, labels):
    """Orientation of the mesh in the source frame from its own anatomy."""
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    tri, ids = np.asarray(mesh.triangles), np.asarray(mesh.surface_ids)
    cells = np.asarray(mesh.cells)
    needed = [(130, "RV cavity"), (131, "LV cavity")]
    if any(not (ids == sid).any() for sid, _ in needed) or any(
        not (labels == r).any() for r in (35, 36, 37)
    ):
        return Check("source_frame", UNKNOWN, "needs cavity surfaces 130/131 and rings 35, 36, 37")

    def surface(sid):
        return nodes[np.unique(tri[ids == sid])].mean(0)

    def ring(label):
        return nodes[np.unique(cells[labels == label])].mean(0)

    lv_minus_rv = (surface(131) - surface(130)) * 1e3
    mitral, tricuspid, aortic = ring(37), ring(36), ring(35)
    lv_nodes = nodes[np.unique(tri[ids == 131])]
    apex = lv_nodes[np.argmax(np.linalg.norm(lv_nodes - mitral, axis=1))]
    axis = (mitral - apex) / np.linalg.norm(mitral - apex)
    tricuspid_minus_mitral = (tricuspid - mitral) * 1e3
    aortic_minus_mitral = (aortic - mitral) * 1e3
    tests = {
        "LV centroid on the +x (patient left) side of the RV": lv_minus_rv[0] > FRAME_MARGIN_MM,
        "RV anterior (-y) of the LV": lv_minus_rv[1] > FRAME_MARGIN_MM,
        "apex-to-mitral axis has a +z (superior) component": axis[2] > FRAME_MIN_AXIS_Z,
        "tricuspid ring on the -x (patient right) side of the mitral ring": (
            tricuspid_minus_mitral[0] < -FRAME_MARGIN_MM
        ),
        "tricuspid and aortic rings anterior (-y) of the mitral ring": (
            tricuspid_minus_mitral[1] < 0 and aortic_minus_mitral[1] < 0
        ),
    }
    failed = [name for name, ok in tests.items() if not ok]
    numbers = {
        "lv_minus_rv_mm": lv_minus_rv,
        "apex_to_mitral_axis": axis,
        "tricuspid_minus_mitral_mm": tricuspid_minus_mitral,
        "aortic_minus_mitral_mm": aortic_minus_mitral,
        "tests": tests,
    }
    return Check(
        "source_frame",
        PASS if not failed else FAIL,
        "orientation x left, y posterior, z superior "
        + ("confirmed" if not failed else f"not confirmed: failed {failed}")
        + f"; LV minus RV centroid {np.round(lv_minus_rv, 1).tolist()} mm, apex-to-mitral axis "
        f"{np.round(axis, 2).tolist()} (main-root12: [39.8, 25.4, 3.1] mm, [-0.51, 0.66, 0.55])",
        numbers,
    )


# ----------------------------------------------------------------------------- entry point
LEGACY_KNOWN = {
    "epicardium_covers_outer_myocardium": (
        "measured property of the hand-edited mesh (faces in no surface; cause not determined)"
    ),
}


def check_mesh(
    mesh: CandidateMesh,
    *,
    legacy: bool = False,
    stage: str = "candidate",
    material_labels=None,
    basis_tolerance: float = 1e-6,
    min_dihedral_deg: float = 4.0,
    min_mean_ratio: float = 0.04,
    max_uncovered_fraction: float = 0.01,
    ring_main_piece_fraction: float = 0.98,
    thickness_bounds_mm: tuple[float, float] = (0.5, 40.0),
    quality_reference: dict | None = ROOT12_REFERENCE,
    vessels: VT.VesselTable | None = None,
) -> ContractReport:
    """Run every contract check; see the module docstring for the statuses.

    Element-quality thresholds default to half of the worst element of main-root12 (minimum
    dihedral 8.8 deg, mean ratio 0.076): a candidate must not be much worse than the mesh the
    solver is qualified on.

    ``stage``: ``"candidate"`` (before the surround pad: 60/61 and surface 161 optional) or
    ``"case"`` (the mesh a case is prepared from: pad and fixed nodes required).
    ``material_labels``: labels that have a ``Mat_<label>`` block in the settings, if known.
    ``vessels``: the heart's vessel table (``vessel_table``); its vein mouths are the required
    caps and its end caps the vessel-end rule's. Default: case 250's table (six vein mouths).
    """
    if stage not in ("candidate", "case"):
        raise ValueError("stage must be 'candidate' or 'case'")
    arrays = {
        k: np.asarray(getattr(mesh, k))
        for k in ("nodes", "cells", "labels", "triangles", "surface_ids", "basis")
    }
    mesh = CandidateMesh(**{**mesh.__dict__, **arrays})
    first = _well_formed(mesh)
    meta = {
        "source": mesh.source,
        "legacy": legacy,
        "stage": stage,
        "thresholds": {
            "basis_tolerance": basis_tolerance,
            "min_dihedral_deg": min_dihedral_deg,
            "min_mean_ratio": min_mean_ratio,
            "max_uncovered_fraction": max_uncovered_fraction,
            "ring_main_piece_fraction": ring_main_piece_fraction,
            "thickness_bounds_mm": thickness_bounds_mm,
            "pad": pad_checks.THRESHOLDS,
        },
    }
    if first.status != PASS:
        return ContractReport([first], {**meta, "note": "malformed inputs: no further check ran"})
    labels = np.asarray(mesh.labels).astype(np.int64)
    index = _Index(mesh)
    checks = [first, _volumes(mesh, labels)]
    # a negative cell makes every orientation-dependent result below unreliable
    checks.append(_quality(mesh, quality_reference, min_dihedral_deg, min_mean_ratio))
    checks.append(_components_check(mesh, index, labels))
    checks += _labels(mesh, legacy, stage)
    checks += _basis(mesh, basis_tolerance)
    checks += _surfaces(mesh, stage, vessels)
    cavity_checks, cell_less = _cavities(mesh, index, labels)
    checks += cavity_checks
    checks += _caps(mesh, index, cell_less)
    checks.append(_arterial_lumens(mesh, index))
    checks += _epicardium(mesh, index, labels, max_uncovered_fraction)
    checks.append(_rings(mesh, index, labels, ring_main_piece_fraction))
    checks.append(_surface_overlaps(mesh, index))
    checks.append(_orifice_geometry(mesh, index))
    checks.append(_thickness(mesh, index, labels, thickness_bounds_mm))
    checks.append(_mesh_size(mesh))
    checks.append(_boundary_census(mesh, index, labels))
    checks.append(_ventricular_coordinates(mesh, index, labels))
    checks.append(_fixed_nodes(mesh, stage, vessels))
    checks.append(_source_frame(mesh, labels))
    if np.isin(labels, PAD_LABELS).any() or (mesh.surface_ids == PAD_FACE).any():
        checks += _pad(mesh, labels, legacy)
    elif mesh.pericardial_sac is not None:
        checks.extend(_sac_topology(mesh, index, labels))
    elif stage == "case":
        checks.append(
            Check("pad_present", FAIL, "stage case needs the pad cells 60/61 and surface 161")
        )
    checks.append(_states(mesh))
    checks.append(_materials(labels, material_labels))
    if legacy:
        for check in checks:
            if check.status == FAIL and check.name in LEGACY_KNOWN:
                check.legacy_known = True
                check.message += f" [legacy: {LEGACY_KNOWN[check.name]}]"
    return ContractReport(checks, meta)
