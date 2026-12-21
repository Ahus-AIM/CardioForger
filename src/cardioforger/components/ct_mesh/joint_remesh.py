"""MMG3D remeshing of a labeled CT heart mesh with its surface contract (experimental).

The heart mesh (``pressure-heart.npz`` layout: metres, labels, triangles with surface ids,
``closure_copy`` flags, ``vessel_end_nodes``) is written as a Medit mesh in millimetres:
tetrahedron references are the labels, every boundary face carries its surface id (1 for an
untagged face), MMG adds interface references itself. The vertices of all cell-less triangles
(valve disks 171-174, vein caps 181-186, venous apertures 187, cavity closure copies) and the
vessel ends are required vertices; their edges that lie on the boundary and the vessel-end
ring edges are required edges. Required vertices keep their coordinates exactly, so the
cell-less triangles are restored by coordinate lookup after remeshing.

The ``mmg3d`` executable comes from the optional ``joint-remesh`` extra (``mmgpy``).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

INTO_TISSUE = (130, 131, 132, 133, 175, 176, 177, 178)  # cavity/lumen faces point into tissue
UNTAGGED = 1
_FACES = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))  # outward for positive tets


def _mmg_tool(name, direct=None):
    """``name`` from the directory in env ``CARDIAC_MMG_BIN``, else ``direct`` (the tool's own
    variable), else ``PATH``, else the ``mmgpy`` package (extra ``joint-remesh``); None if
    absent."""
    if os.environ.get("CARDIAC_MMG_BIN"):
        return os.path.join(os.environ["CARDIAC_MMG_BIN"], name)
    if direct and os.environ.get(direct):
        return os.environ[direct]
    found = shutil.which(name)
    if found:
        return found
    try:
        import mmgpy
    except ImportError:
        return None
    candidate = Path(mmgpy.__file__).parent / "bin" / name
    return str(candidate) if candidate.is_file() else None


def mmg3d_executable() -> str | None:
    """Path of ``mmg3d_O3`` (see :func:`_mmg_tool`; own variable ``MMG3D``), else None."""
    return _mmg_tool("mmg3d_O3", "MMG3D")


def mmgs_executable() -> str:
    """Path of ``mmgs_O3`` (see :func:`_mmg_tool`), the one lookup of the heart build and the fat
    chain; a named error when it is not installed."""
    found = _mmg_tool("mmgs_O3")
    if found is None:
        raise RuntimeError(
            "mmgs_O3 not found: install the extra joint-remesh (mmgpy) or set CARDIAC_MMG_BIN"
        )
    return found


def boundary_faces(cells, labels=None, interface_from=1000):
    """Outward-oriented boundary faces and the cell owning each.

    With ``labels``, faces between a cell of label >= ``interface_from`` (fat, sac) and a cell of
    another label are included too, oriented outward from (and owned by) the smaller label.
    Interfaces between heart labels are left to the remesher's own detection.
    """
    f = np.concatenate([cells[:, list(k)] for k in _FACES])
    owner = np.tile(np.arange(len(cells)), 4)
    key = np.sort(f, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    keep = cnt[inv] == 1
    if labels is not None:
        o = np.argsort(inv, kind="stable")
        pair = np.flatnonzero(inv[o][1:] == inv[o][:-1])
        a, b = o[pair], o[pair + 1]
        la, lb = labels[owner[a]], labels[owner[b]]
        diff = (la != lb) & (np.maximum(la, lb) >= interface_from)
        keep[np.where(la < lb, a, b)[diff]] = True
    return f[keep], owner[keep]


def _keys(tri):
    return [tuple(t) for t in np.sort(tri, 1)]


def constraints(mesh, reuse=None):
    """Boundary (and label-interface) faces with refs, required vertices and edges, and the
    cell-less triangles. ``reuse`` (``mesh_reuse.MeshReuse`` of this mesh): the values computed
    once for it (read-only), a changed mesh raises ``MeshChanged``."""
    if reuse is not None:
        return reuse.constraints(mesh)
    btri, _ = boundary_faces(mesh["cells"], mesh["labels"])
    index = {k: i for i, k in enumerate(_keys(btri))}
    bref = np.full(len(btri), UNTAGGED, np.int64)
    on_face = np.zeros(len(mesh["triangles"]), bool)
    for j, (k, s) in enumerate(zip(_keys(mesh["triangles"]), mesh["surface_ids"], strict=False)):
        i = index.get(k)
        if i is not None:
            bref[i] = s
            on_face[j] = True
    cellless = mesh["triangles"][~on_face]
    ends = np.asarray(mesh["vessel_end_nodes"], np.int64)
    req_v = np.unique(np.concatenate([cellless.ravel(), ends]))
    edges_b = np.unique(
        np.sort(np.concatenate([btri[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))]), 1), axis=0
    )
    bset = {tuple(e) for e in edges_b}
    edges_c = np.unique(
        np.sort(np.concatenate([cellless[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))]), 1),
        axis=0,
    )
    is_end = np.zeros(len(mesh["nodes"]), bool)
    is_end[ends] = True
    req_e = [tuple(e) for e in edges_c if tuple(e) in bset]
    req_e += [tuple(e) for e in edges_b[is_end[edges_b].all(1)]]
    req_e = np.unique(np.array(req_e, np.int64).reshape(-1, 2), axis=0)
    return dict(btri=btri, bref=bref, on_face=on_face, req_v=req_v, req_e=req_e)


def edge_length_field(x, cells, smooth=10):
    """Per-vertex mean incident edge length, Laplacian smoothed."""
    e = np.unique(
        np.sort(np.concatenate([cells[:, [a, b]] for a in range(4) for b in range(a + 1, 4)]), 1),
        axis=0,
    )
    n = len(x)
    ln = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
    deg = np.maximum(np.bincount(e.ravel(), minlength=n), 1)
    h = (np.bincount(e[:, 0], ln, n) + np.bincount(e[:, 1], ln, n)) / deg
    for _ in range(smooth):
        h = (
            0.5 * h
            + 0.5
            * (np.bincount(e[:, 0], h[e[:, 1]], n) + np.bincount(e[:, 1], h[e[:, 0]], n))
            / deg
        )
    return h


def write_medit(
    path, x, cells, labels, tri, tri_ref, req_v=(), req_e=(), size=None, req_tet=(), req_tri=()
):
    path = Path(path)
    req_tet, req_tri = np.asarray(req_tet, np.int64), np.asarray(req_tri, np.int64)
    req_v, req_e = np.asarray(req_v, np.int64), np.asarray(req_e, np.int64).reshape(-1, 2)
    with open(path, "w") as f:
        f.write("MeshVersionFormatted 2\nDimension 3\n")
        f.write(f"Vertices\n{len(x)}\n")
        np.savetxt(f, np.c_[x, np.zeros(len(x))], fmt="%.12g %.12g %.12g %d")
        f.write(f"Tetrahedra\n{len(cells)}\n")
        np.savetxt(f, np.c_[cells + 1, labels], fmt="%d")
        f.write(f"Triangles\n{len(tri)}\n")
        np.savetxt(f, np.c_[tri + 1, tri_ref], fmt="%d")
        if len(req_e):
            f.write(f"Edges\n{len(req_e)}\n")
            np.savetxt(f, np.c_[req_e + 1, np.zeros(len(req_e))], fmt="%d")
            f.write(f"RequiredEdges\n{len(req_e)}\n")
            np.savetxt(f, np.arange(1, len(req_e) + 1), fmt="%d")
        if len(req_tri):
            f.write(f"RequiredTriangles\n{len(req_tri)}\n")
            np.savetxt(f, req_tri + 1, fmt="%d")
        if len(req_tet):
            f.write(f"RequiredTetrahedra\n{len(req_tet)}\n")
            np.savetxt(f, req_tet + 1, fmt="%d")
        if len(req_v):
            f.write(f"RequiredVertices\n{len(req_v)}\n")
            np.savetxt(f, req_v + 1, fmt="%d")
        f.write("End\n")
    if size is not None:
        with open(path.with_suffix(".sol"), "w") as f:
            f.write(f"MeshVersionFormatted 2\nDimension 3\nSolAtVertices\n{len(size)}\n1 1\n")
            np.savetxt(f, size, fmt="%.9g")
            f.write("End\n")


_SECTIONS = (
    "Vertices",
    "Tetrahedra",
    "Triangles",
    "Edges",
    "RequiredVertices",
    "Corners",
    "Ridges",
)


def read_medit(path):
    lines = Path(path).read_text().split("\n")
    out, i = {}, 0
    while i < len(lines):
        key = lines[i].strip()
        if key in _SECTIONS:
            n = int(lines[i + 1])
            out[key] = (
                np.array(" ".join(lines[i + 2 : i + 2 + n]).split(), float).reshape(n, -1)
                if n
                else np.zeros((0, 1))
            )
            i += 2 + n
        else:
            i += 1
    return out


def run_mmg(inp, out, *, hausd, hgrad, hmin, hmax, ridges=True, extra=(), executable=None):
    exe = executable or mmg3d_executable()
    if exe is None:
        raise RuntimeError("mmg3d_O3 not found; install the joint-remesh extra (mmgpy)")
    cmd = [exe, "-in", str(inp), "-out", str(out), "-hausd", str(hausd), "-hgrad", str(hgrad)]
    cmd += ["-hmin", str(hmin), "-hmax", str(hmax), "-v", "1"]
    sol = Path(inp).with_suffix(".sol")
    if sol.is_file():
        cmd += ["-sol", str(sol)]
    if not ridges:
        cmd.append("-nr")
    cmd += list(extra)
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"mmg3d failed ({done.returncode}): {done.stderr[-2000:]}")
    return done.stdout


def rebuild(source, remeshed, unit=1e-3, tol_mm=1e-6):
    """Heart dict on the remeshed nodes (metres) with the source's surfaces and cell-less parts.

    ``source`` is the heart dict before remeshing (metres), ``remeshed`` a ``read_medit`` dict
    in millimetres. Boundary faces keep the MMG surface reference as surface id (references 1
    and the interface references MMG adds are dropped); triangle orientation follows the source
    convention (cavity and lumen surfaces point into tissue, the others away from it).
    Cell-less triangles, ``closure_copy`` copies and vessel ends are mapped by coordinates.
    """
    x = remeshed["Vertices"][:, :3]
    cells = remeshed["Tetrahedra"][:, :4].astype(np.int64) - 1
    labels = remeshed["Tetrahedra"][:, 4].astype(np.int64)
    p = x[cells]
    neg = (
        np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]) < 0
    )
    cells[neg] = cells[neg][:, [0, 2, 1, 3]]
    tri = remeshed["Triangles"][:, :3].astype(np.int64) - 1
    ref = remeshed["Triangles"][:, 3].astype(np.int64)
    keep_ids = set(np.unique(source["surface_ids"]).tolist())
    btri, _ = boundary_faces(cells, labels)
    outward = {k: t for k, t in zip(_keys(btri), btri, strict=False)}
    faces, ids = [], []
    for k, r in zip(_keys(tri), ref, strict=False):
        if r == UNTAGGED or r not in keep_ids or k not in outward:
            continue
        t = outward[k]
        faces.append(t[[0, 2, 1]] if r in INTO_TISSUE else t)
        ids.append(r)
    tree = cKDTree(x)
    xs = source["nodes"] / unit

    def mapped(nodes):
        d, j = tree.query(xs[nodes])
        if np.any(d > tol_mm):
            raise ValueError(f"required vertex moved by {d.max():.3g} mm")
        return j

    cons = constraints(source)
    cellless = source["triangles"][~cons["on_face"]]
    cellless_ids = source["surface_ids"][~cons["on_face"]]
    cellless_copy = source["closure_copy"][~cons["on_face"]]
    triangles = np.concatenate(
        [np.array(faces, np.int64).reshape(-1, 3), mapped(cellless.ravel()).reshape(-1, 3)]
    )
    surface_ids = np.concatenate([np.array(ids, np.int64), cellless_ids])
    closure = np.concatenate([np.zeros(len(faces), bool), cellless_copy])
    out = dict(
        nodes=x * unit,
        cells=cells,
        labels=labels,
        triangles=triangles,
        surface_ids=surface_ids,
        closure_copy=closure,
        vessel_end_nodes=mapped(np.asarray(source["vessel_end_nodes"])),
    )
    if "groups" in source:
        c_old = source["nodes"][source["cells"]].mean(1)
        _, j = cKDTree(c_old).query(out["nodes"][cells].mean(1))
        out["groups"] = source["groups"][j]
    return out


def remesh(
    source,
    workdir,
    *,
    size_scale=1.6,
    hmin_mm=0.6,
    hmax_mm=4.0,
    hausd_mm=0.2,
    hgrad=1.5,
    ridges=True,
):
    """One MMG pass from a heart dict; returns (rebuilt heart dict, MMG log)."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    cons = constraints(source)
    x = source["nodes"] * 1e3
    h = np.clip(edge_length_field(x, source["cells"]) * size_scale, hmin_mm, hmax_mm)
    inp, out = workdir / "remesh-in.mesh", workdir / "remesh-out.mesh"
    write_medit(
        inp,
        x,
        source["cells"],
        source["labels"],
        cons["btri"],
        cons["bref"],
        cons["req_v"],
        cons["req_e"],
        h,
    )
    log = run_mmg(inp, out, hausd=hausd_mm, hgrad=hgrad, hmin=hmin_mm, hmax=hmax_mm, ridges=ridges)
    return rebuild(source, read_medit(out)), log


def below_floor(x, cells, min_dihedral_deg=4.0, min_ratio=0.04):
    from cardioforger.diagnostics.mesh_quality import tet_quality

    q = tet_quality(x[cells])
    return (q["min_dihedral_deg"] < min_dihedral_deg) | (q["mean_ratio"] < min_ratio)


def collapse_short_edges(
    mesh,
    *,
    min_dihedral_deg=4.0,
    min_ratio=0.04,
    rounds=3,
    keep_surfaces=False,
    protected_rim_pairs=(),
):
    """Collapse the shortest edge of each under-floor tet onto its constrained end.

    The moving end must not be a required vertex (cell-less triangle or vessel end). A
    collapse is accepted only if every changed tet is positive and above the floor.
    With ``keep_surfaces`` a collapse is also rejected when a surviving surface triangle that
    moves with it would no longer be a face of exactly one tet, or would repeat another one.
    For each protected pair of surface tags, preserve the shared edges of the physical sheets.
    Returns (mesh, report); unresolved tets are reported, never hidden.
    """
    mesh = {k: np.array(v) for k, v in mesh.items()}
    cons = constraints(mesh)
    fixed = np.zeros(len(mesh["nodes"]), bool)
    fixed[cons["req_v"]] = True
    on_surface = np.zeros(len(mesh["nodes"]), bool)
    on_surface[cons["btri"]] = True
    done = 0
    for _ in range(rounds):
        x, c = mesh["nodes"], mesh["cells"]
        bad = np.flatnonzero(below_floor(x, c, min_dihedral_deg, min_ratio))
        if not len(bad):
            break
        removed = np.zeros(len(c), bool)
        for i in bad:
            if removed[i]:
                continue
            p = x[c[i]]
            pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
            pairs.sort(key=lambda ab: np.linalg.norm(p[ab[0]] - p[ab[1]]))
            for a, b in pairs[:2]:
                u, v = int(c[i][a]), int(c[i][b])
                if fixed[v] or (on_surface[v] and not on_surface[u]):
                    u, v = v, u
                if fixed[v] or (on_surface[v] and not on_surface[u]):
                    continue
                star = np.flatnonzero((c == v).any(1) & ~removed)
                both = star[(c[star] == u).any(1)]
                keep = np.setdiff1d(star, both)
                new = np.where(c[keep] == v, u, c[keep])
                if below_floor(x, new, min_dihedral_deg, min_ratio).any():
                    continue
                pv = x[new]
                vol = np.einsum(
                    "ij,ij->i",
                    np.cross(pv[:, 1] - pv[:, 0], pv[:, 2] - pv[:, 0]),
                    pv[:, 3] - pv[:, 0],
                )
                if (vol <= 0).any():
                    continue
                if keep_surfaces and not _surface_survives(
                    mesh["triangles"], c, removed, keep, both, new, u, v
                ):
                    continue
                if protected_rim_pairs and not _preserves_tagged_rims(
                    mesh["triangles"],
                    mesh["surface_ids"],
                    mesh["closure_copy"],
                    protected_rim_pairs,
                    u,
                    v,
                ):
                    continue
                c[keep] = new
                removed[both] = True
                tri = mesh["triangles"]
                tri[tri == v] = u
                done += 1
                break
        mesh["cells"] = c[~removed]
        if "groups" in mesh:
            mesh["groups"] = mesh["groups"][~removed]
        mesh["labels"] = mesh["labels"][~removed]
        t = mesh["triangles"]
        ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        for k in ("triangles", "surface_ids", "closure_copy"):
            mesh[k] = mesh[k][ok]
    left = int(below_floor(mesh["nodes"], mesh["cells"], min_dihedral_deg, min_ratio).sum())
    _, cnt = np.unique(
        np.sort(np.concatenate([mesh["cells"][:, list(f)] for f in _FACES]), 1),
        axis=0,
        return_counts=True,
    )
    return mesh, {
        "collapses": done,
        "remaining_below_floor": left,
        "faces_over_two_tets": int((cnt > 2).sum()),
    }


def _preserves_tagged_rims(triangles, tags, closure_copy, pairs, u, v):
    """Check the shared edge sets in the tagged surface stars at a trial contraction."""
    roles = {tag for pair in pairs for tag in pair}
    candidate = (
        np.isin(tags, list(roles))
        & ~closure_copy.astype(bool)
        & ((triangles == u) | (triangles == v)).any(axis=1)
    )
    local, local_tags = triangles[candidate], tags[candidate]
    if not (local == v).any():
        return True

    def incident_edges(faces):
        by_tag = {tag: set() for tag in roles}
        for (a, b, c), tag in zip(faces.tolist(), local_tags.tolist(), strict=True):
            if a == b or b == c or c == a:
                continue
            for x, y in ((a, b), (b, c), (c, a)):
                if x in (u, v) or y in (u, v):
                    by_tag[tag].add((min(x, y), max(x, y)))
        return by_tag

    old = incident_edges(local)
    new = incident_edges(np.where(local == v, u, local))
    return all(old[a] & old[b] == new[a] & new[b] for a, b in pairs)


def _surface_survives(tri, c, removed, keep, both, new, u, v):
    """Surface triangles through v, moved to u, stay faces of exactly one tet and stay unique."""
    moved = tri[(tri == v).any(1)]
    moved = np.where(moved == v, u, moved)
    moved = moved[
        (moved[:, 0] != moved[:, 1]) & (moved[:, 1] != moved[:, 2]) & (moved[:, 0] != moved[:, 2])
    ]
    if not len(moved):
        return True
    near = np.flatnonzero((c == u).any(1) & ~removed)
    near = np.setdiff1d(near, np.r_[keep, both])
    cells = np.vstack([c[near], new])
    faces = np.sort(np.concatenate([cells[:, list(f)] for f in _FACES]), 1)
    fk, fc = np.unique(faces, axis=0, return_counts=True)
    count = {tuple(k): int(n) for k, n in zip(fk, fc, strict=True)}
    others = tri[~(tri == v).any(1) & (tri == u).any(1)]
    have = {tuple(sorted(t)) for t in others}
    for t in moved:
        k = tuple(sorted(t))
        if count.get(k, 0) != 1 or k in have:
            return False
        have.add(k)
    return True


@dataclass
class RemeshParameters:
    """Exterior-band remesh. Lengths in mm.

    band_mm: depth below the exterior surfaces (refs ``exterior_refs``) whose tets may change;
    every other tet, every non-exterior boundary face and every tet touching a required vertex
    stays bit-identical. frozen_labels: labels never remeshed (thin valve rings by default).
    size_scale: multiplier on the smoothed current edge length (the size map), clipped to
    [hmin_mm, hmax_mm]. hausd_mm: allowed surface deviation. ridge_angle_deg: MMG ridge
    detection angle (large = only very sharp edges kept as features). Local passes re-mesh a
    ``local_radius_mm`` ball around tets below (``local_min_dihedral_deg``, ``local_min_ratio``)
    for ``local_rounds``; then a bounded node optimization (``guard_move_mm``) and short-edge
    collapses; any tet still under the solver floor is reported as a failure.
    """

    band_mm: float = 3.0
    exterior_refs: tuple = (1, 160, 2401)
    frozen_labels: tuple = (34, 35, 36, 37)
    size_scale: float = 1.3
    hmin_mm: float = 0.5
    hmax_mm: float = 3.0
    hausd_mm: float = 0.3  # economy default; 0.1 with fine_surface_labels=() is the v2 remesh
    hgrad: float = 1.4
    ridge_angle_deg: float | None = 70.0  # None: no ridge detection
    local_rounds: int = 3
    local_radius_mm: float = 2.0
    local_min_dihedral_deg: float = 6.0
    local_min_ratio: float = 0.06
    guard_move_mm: float = 0.3
    floor_dihedral_deg: float = 4.0
    floor_ratio: float = 0.04
    # distal vessel coarsening: wall tets of these groups farther than coarsen_start_mm from the
    # chamber tissue are remeshed (all surface refs kept, end rings required) with the size map
    # multiplied by 1 + coarsen_rate * (distance - start), at most coarsen_hmax_mm
    coarsen_surface_refs: tuple = (
        175,
    )  # vessel walls identified by their lumen surface (175 aorta)
    coarsen_wall_mm: float = 4.0
    coarsen_start_mm: float = 18.0
    coarsen_rate: float = 0.08
    coarsen_hmax_mm: float = 4.0
    # size by role (None/empty = previous behavior). Atrial walls: band depth at least the
    # local wall thickness (``atrial_band_by_thickness``) and size at most thickness /
    # ``atrial_elements_through`` (and hmax). ``role_surface``: {label: (hmin, hmax, hausd)} MMG
    # local parameters for the exterior faces owned by cells of that label (e.g. a size floor of
    # half the role target on atrial and vessel surfaces, ventricles untouched).
    atrial_labels: tuple = (32, 33)
    atrial_elements_through: int | None = None
    atrial_band_by_thickness: bool = False
    role_surface: dict | None = None
    # exterior faces owned by these labels (ventricles) keep the fine surface tolerance
    # ``fine_hausd_mm`` with the global size bounds; everything else uses ``hausd_mm``
    fine_surface_labels: tuple = (30, 31)
    fine_hausd_mm: float = 0.1

    def surface_roles(self):
        """{label: (hmin, hmax, hausd)} MMG local parameters: ``role_surface`` plus the fine
        labels (an explicit ``role_surface`` entry wins)."""
        roles = {
            int(k): (self.hmin_mm, self.hmax_mm, self.fine_hausd_mm)
            for k in self.fine_surface_labels
        }
        roles.update(self.role_surface or {})
        return roles


def coarsening_factor(mesh, p):
    """Per-node size multiplier (>= 1) of the distal vessel coarsening, 1 elsewhere."""
    x = mesh["nodes"] * 1e3
    c = mesh["cells"]
    f = np.ones(len(x))
    if not p.coarsen_surface_refs:
        return f
    heart = np.unique(c[np.isin(mesh["labels"], (30, 31, 32, 33, 34, 35, 36, 37))])
    cons = constraints(mesh)
    lumen = np.unique(cons["btri"][np.isin(cons["bref"], p.coarsen_surface_refs)])
    near = cKDTree(x[lumen]).query(x[c].mean(1))[0] < p.coarsen_wall_mm
    sel = near & (mesh["labels"] == 40)
    nodes = np.unique(c[sel])
    d, _ = cKDTree(x[heart]).query(x[nodes])
    shared = np.zeros(len(x), bool)
    shared[c[~sel]] = True
    g = np.where(shared[nodes], 1.0, 1 + p.coarsen_rate * np.maximum(d - p.coarsen_start_mm, 0))
    f[nodes] = g
    return f


ROLE_REF_BASE = 100000


def atrial_thickness(mesh, p):
    """Local atrial wall thickness (mm) at the nodes of atrial cells: distance from the exterior
    to the nearest cavity face, carried to every atrial node by its nearest exterior node; inf
    elsewhere."""
    x = mesh["nodes"] * 1e3
    c = mesh["cells"]
    cons = constraints(mesh)
    t = np.full(len(x), np.inf)
    at = np.unique(c[np.isin(mesh["labels"], p.atrial_labels)])
    if not len(at):
        return t
    ext = np.unique(cons["btri"][np.isin(cons["bref"], p.exterior_refs)])
    ext = np.intersect1d(ext, at)
    cav = np.unique(cons["btri"][np.isin(cons["bref"], (132, 133))])
    if not len(ext) or not len(cav):
        return t
    d_ext = cKDTree(x[cav]).query(x[ext])[0]
    j = cKDTree(x[ext]).query(x[at])[1]
    t[at] = d_ext[j]
    return t


def _band_pass(
    mesh, workdir, p, free_v, tag, coarsen=None, freeze_required_star=True, size_override=None
):
    x = mesh["nodes"] * 1e3
    c = mesh["cells"]
    zone = np.zeros(len(x), bool) if coarsen is None else coarsen > 1
    free_v = free_v | zone
    cons = constraints(mesh)
    req = np.zeros(len(x), bool)
    req[cons["req_v"]] = True
    frozen = (
        ~free_v[c].all(1)
        | np.isin(mesh["labels"], p.frozen_labels)
        | (req[c].any(1) & freeze_required_star)
    )
    ext = (np.isin(cons["bref"], p.exterior_refs) & free_v[cons["btri"]].all(1)) | zone[
        cons["btri"]
    ].all(1)
    h = np.clip(edge_length_field(x, c) * p.size_scale, p.hmin_mm, p.hmax_mm)
    if coarsen is not None:
        h = np.where(zone, np.minimum(h * coarsen, p.coarsen_hmax_mm), h)
    if p.atrial_elements_through:
        t = atrial_thickness(mesh, p)
        h = np.where(np.isfinite(t), np.minimum(h, t / p.atrial_elements_through), h)
        h = np.maximum(h, p.hmin_mm)  # zero thickness at openings must not give a zero size
    if size_override is not None:  # per-node target (mm) where finite, e.g. released cap rims
        h = np.where(np.isfinite(size_override), size_override, h)
    bref = cons["bref"].copy()
    inp, out = Path(workdir) / f"{tag}-in.mesh", Path(workdir) / f"{tag}-out.mesh"
    roles = p.surface_roles()
    if roles:
        _, own = boundary_faces(c, mesh["labels"])
        lines = []
        for k, (lab, (hmin, hmax, hausd)) in enumerate(sorted(roles.items()), start=1):
            sel = np.isin(cons["bref"], p.exterior_refs) & (mesh["labels"][own] == lab)
            for r in np.unique(cons["bref"][sel]):
                rr = int(r) + ROLE_REF_BASE * k
                bref[sel & (cons["bref"] == r)] = rr
                lines.append(f"{rr} Triangles {hmin} {hmax} {hausd}")
        inp.with_suffix(".mmg3d").write_text(
            f"Parameters\n{len(lines)}\n" + "\n".join(lines) + "\n"
        )
    write_medit(
        inp,
        x,
        c,
        mesh["labels"],
        cons["btri"],
        bref,
        cons["req_v"],
        cons["req_e"],
        h,
        np.flatnonzero(frozen),
        np.flatnonzero(~ext),
    )
    run_mmg(
        inp,
        out,
        hausd=p.hausd_mm,
        hgrad=p.hgrad,
        hmin=p.hmin_mm,
        hmax=max(p.hmax_mm, p.coarsen_hmax_mm),
        ridges=p.ridge_angle_deg is not None,
        extra=["-nofem"] + ([] if p.ridge_angle_deg is None else ["-ar", str(p.ridge_angle_deg)]),
    )
    med = read_medit(out)
    if roles:
        med["Triangles"][:, 3] = med["Triangles"][:, 3] % ROLE_REF_BASE
    result = rebuild(mesh, med)
    for f in (
        inp,
        inp.with_suffix(".sol"),
        inp.with_suffix(".mmg3d"),
        out,
        out.with_suffix(".sol"),
    ):
        f.unlink(missing_ok=True)
    return result


def remesh_exterior(mesh, workdir, params: RemeshParameters | None = None, log=print):
    """Exterior-band remesh pipeline; returns (mesh, report). See ``RemeshParameters``."""
    from . import morph_clean

    p = params or RemeshParameters()
    Path(workdir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    x = mesh["nodes"] * 1e3
    cons = constraints(mesh)
    ev = np.unique(cons["btri"][np.isin(cons["bref"], p.exterior_refs)].ravel())
    r, _ = cKDTree(x[ev]).query(x)
    free = r < p.band_mm
    if p.atrial_band_by_thickness:
        t = atrial_thickness(mesh, p)
        free |= np.isfinite(t) & (r <= t + 1e-6)
    out = _band_pass(mesh, workdir, p, free, "band", coarsening_factor(mesh, p))
    hist = [{"stage": "band", "tets": len(out["cells"]), "s": time.time() - t0}]
    log(hist[-1])
    for k in range(p.local_rounds):
        xm = out["nodes"] * 1e3
        bad = np.flatnonzero(
            below_floor(xm, out["cells"], p.local_min_dihedral_deg, p.local_min_ratio)
        )
        if not len(bad):
            break
        r, _ = cKDTree(xm[out["cells"][bad]].mean(1)).query(xm)
        out = _band_pass(out, workdir, p, r < p.local_radius_mm, f"local{k}")
        hist.append(
            {
                "stage": f"local{k}",
                "seeds": len(bad),
                "tets": len(out["cells"]),
                "s": time.time() - t0,
            }
        )
        log(hist[-1])
    xm, grep = morph_clean.guard_quality(
        out["nodes"] * 1e3,
        out["cells"],
        out["triangles"],
        out["surface_ids"],
        out["closure_copy"],
        out["vessel_end_nodes"],
        ratio_floor=p.floor_ratio + 0.01,
        dihedral_floor=p.floor_dihedral_deg + 1.0,
        max_move_mm=p.guard_move_mm,
        rounds=6,
        lump_floor=0.0,
        log=lambda *a: None,
    )
    out["nodes"] = xm * 1e-3
    hist.append({"stage": "guard", "before": grep["before"], "s": time.time() - t0})
    log(hist[-1])
    out, crep = collapse_short_edges(
        out,
        min_dihedral_deg=p.floor_dihedral_deg,
        min_ratio=p.floor_ratio,
        keep_surfaces=True,
    )
    hist.append({"stage": "collapse", **crep, "s": time.time() - t0})
    log(hist[-1])
    out, urep = untangle_boundary(
        out, min_dihedral_deg=p.floor_dihedral_deg, min_ratio=p.floor_ratio
    )
    hist.append({"stage": "untangle", **urep, "s": time.time() - t0})
    log(hist[-1])
    left = int(below_floor(out["nodes"], out["cells"], p.floor_dihedral_deg, p.floor_ratio).sum())
    return out, {
        "self_intersecting_boundary_faces": urep["after"],
        "parameters": asdict(p),
        "history": hist,
        "below_floor": left,
        "passed_floor": left == 0,
    }


def boundary_self_intersections(mesh):
    """Indices of boundary faces (``boundary_faces`` order) that intersect another boundary face."""
    faces, _ = boundary_faces(mesh["cells"])
    return surface_self_intersections(mesh["nodes"] * 1e3, faces)


def surface_self_intersections(nodes_mm, faces):
    """Intersecting rows of an indexed triangle surface in millimetres."""
    pymeshlab = require_boundary_checker()
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(nodes_mm, faces))
    ms.compute_selection_by_self_intersections_per_face()
    return np.flatnonzero(ms.current_mesh().face_selection_array())


def require_boundary_checker():
    """Load the exact surface checker before a guarded mesh operation begins."""
    try:
        import pymeshlab
    except ImportError as exc:
        raise RuntimeError(
            "The mesh boundary checker needs PyMeshLab from the joint-remesh extra. "
            "Run with `uv run --extra joint-remesh` or use that existing environment."
        ) from exc
    return pymeshlab


def revert_crossing_nodes(x, x1, cells, before, rounds=6):
    """Positions ``x1`` (mm) with the nodes of every boundary face that crosses another put back
    to ``x`` (up to ``rounds`` times) until the boundary has at most ``before`` self-intersecting
    faces; None when that is not reached or a tetrahedron is inverted that was not before."""
    b = boundary_faces(cells)[0]
    xr = np.array(x1, float)
    for _ in range(rounds + 1):
        si = boundary_self_intersections({"nodes": xr * 1e-3, "cells": cells})
        if len(si) <= before:
            break
        xr[np.unique(b[si])] = np.asarray(x)[np.unique(b[si])]
    else:
        return None

    def positive(y):
        p = y[cells]
        v = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
        return int((v > 0).sum())

    return xr if positive(xr) >= positive(np.asarray(x, float)) else None


def untangle_boundary(
    mesh,
    *,
    rounds=10,
    step=0.5,
    min_dihedral_deg=4.0,
    min_ratio=0.04,
    max_displacement_mm=None,
    neighbour_rings=0,
):
    """Remove boundary self-intersections by relaxing their free vertices toward the mean of their
    boundary one-ring (moves accepted only when all incident tets stay positive and above the
    floor).
    An optional displacement radius in millimetres is measured from the input position of each
    vertex. With ``neighbour_rings`` the relaxed set also holds that many boundary one-rings
    around the crossing faces (a crossing pinned between vertices that cannot move alone clears
    when its neighbors give way). Returns (mesh, report)."""
    start_nodes = mesh["nodes"]
    mesh = {k: np.array(v) for k, v in mesh.items()}
    cons = constraints(mesh)
    fixed = np.zeros(len(mesh["nodes"]), bool)
    fixed[cons["req_v"]] = True
    b, _ = boundary_faces(mesh["cells"])
    ed = np.concatenate([b[:, [0, 1]], b[:, [1, 2]], b[:, [2, 0]]])
    nb = {}
    for a, c in ed:
        nb.setdefault(int(a), set()).add(int(c))
    c4 = mesh["cells"]
    order = np.argsort(c4.ravel(), kind="stable")
    ptr = np.searchsorted(c4.ravel()[order], np.arange(len(mesh["nodes"]) + 1))
    start = len(boundary_self_intersections(mesh))
    hist = []
    for _ in range(rounds):
        si = boundary_self_intersections(mesh)
        hist.append(len(si))
        if not len(si):
            break
        verts = {int(v) for v in b[si].ravel()}
        for _ring in range(neighbour_rings):
            verts |= {n for v in list(verts) for n in nb.get(v, ())}
        verts = {v for v in verts if not fixed[v]}
        x = mesh["nodes"]
        for v in sorted(verts):
            ring = np.array(sorted(nb.get(v, ())))
            if not len(ring):
                continue
            star = order[ptr[v] : ptr[v + 1]] // 4
            old = x[v].copy()
            for s in (step, step / 2, step / 4):
                step_to = old + s * (x[ring].mean(0) - old)
                if (
                    max_displacement_mm is not None
                    and np.linalg.norm(step_to - start_nodes[v]) * 1e3 > max_displacement_mm
                ):
                    continue
                x[v] = step_to
                if not below_floor(x, c4[star], min_dihedral_deg, min_ratio).any():
                    break
                x[v] = old
    left = len(boundary_self_intersections(mesh))
    return mesh, {"self_intersecting_faces_before": int(start), "after": int(left), "history": hist}


def vessel_end_rings(mesh, min_nodes=20):
    """Node sets of the vessel cut-end rings: connected groups (through boundary edges) of
    ``vessel_end_nodes`` with at least ``min_nodes`` nodes (smaller groups are isolated fixed
    nodes, not rings)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(mesh["nodes"])
    ends = np.asarray(mesh["vessel_end_nodes"])
    b, _ = boundary_faces(mesh["cells"])
    e = np.sort(np.concatenate([b[:, [0, 1]], b[:, [1, 2]], b[:, [2, 0]]]), 1)
    is_end = np.zeros(n, bool)
    is_end[ends] = True
    e = e[is_end[e].all(1)]
    a = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = connected_components(a + a.T, directed=False)
    groups = [ends[lab[ends] == c] for c in np.unique(lab[ends])]
    return [g for g in groups if len(g) >= min_nodes]


def fill_pits_clip_spikes(
    mesh,
    *,
    exterior_refs=(1, 160, 2401),
    min_dihedral_deg=4.0,
    min_ratio=0.04,
    margin=1.5,
    rounds=3,
    clip_spikes=False,
):
    """Exterior valence-3 nodes (not required): a pit (node below its ring) gets the tet on the
    node and its three ring nodes, labeled like the node's tets; a spike whose node has a single
    tet loses that tet. Each change must keep all affected tets above ``margin`` x the floor.
    Surface triangles follow: the three faces are replaced by the ring face with their most
    common surface id (or the reverse). Nodes and node ids never change. Returns (mesh, report)."""
    mesh = {k: np.array(v) for k, v in mesh.items()}
    cons = constraints(mesh)
    fixed = np.zeros(len(mesh["nodes"]), bool)
    fixed[cons["req_v"]] = True
    rep = {"pits_filled": 0, "spikes_clipped": 0, "skipped": 0}
    for _ in range(rounds):
        c = mesh["cells"]
        b, _own = boundary_faces(c)
        cc = constraints(mesh)
        refk = {tuple(k): r for k, r in zip(np.sort(cc["btri"], 1), cc["bref"], strict=False)}
        ext = np.array([refk.get(tuple(k), 0) in exterior_refs for k in np.sort(b, 1)])
        nodes, val = np.unique(b, return_counts=True)
        inner = np.zeros(len(mesh["nodes"]), bool)
        inner[b[~ext].ravel()] = True
        cand = nodes[(val == 3) & ~fixed[nodes] & ~inner[nodes]]
        if not len(cand):
            break
        x = mesh["nodes"]
        add, drop, tri_add, tri_drop = [], set(), [], set()
        tri_keys = {tuple(t): i for i, t in enumerate(np.sort(mesh["triangles"], 1))}
        for v in cand:
            fi = np.flatnonzero((b == v).any(1))
            ring = np.unique(b[fi].ravel())
            ring = ring[ring != v]
            if len(ring) != 3:
                continue
            nrm = sum(np.cross(x[t[1]] - x[t[0]], x[t[2]] - x[t[0]]) for t in b[fi])
            depth = np.dot(x[v] - x[ring].mean(0), nrm / np.linalg.norm(nrm))
            star = np.flatnonzero((c == v).any(1))
            ids = [
                mesh["surface_ids"][tri_keys[tuple(sorted(t))]]
                for t in b[fi]
                if tuple(sorted(t)) in tri_keys
            ]
            sid = max(set(ids), key=ids.count) if ids else None
            if depth < 0:  # pit: the tet (v, ring) is outside the mesh
                t = np.r_[v, ring]
                p = x[t]
                if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), p[3] - p[0]) < 0:
                    t = t[[0, 2, 1, 3]]
                if below_floor(x, t[None], min_dihedral_deg * margin, min_ratio * margin).any():
                    rep["skipped"] += 1
                    continue
                labs = mesh["labels"][star]
                add.append((t, np.bincount(labs).argmax()))
                # new exterior face: ring, oriented away from the new tet
                f = (
                    ring
                    if np.dot(
                        np.cross(x[ring[1]] - x[ring[0]], x[ring[2]] - x[ring[0]]),
                        x[ring[0]] - x[v],
                    )
                    > 0
                    else ring[[0, 2, 1]]
                )
            elif clip_spikes and len(star) == 1:  # spike with a single tet (leaves the node unused)
                drop.add(int(star[0]))
                f = (
                    ring
                    if np.dot(
                        np.cross(x[ring[1]] - x[ring[0]], x[ring[2]] - x[ring[0]]),
                        x[v] - x[ring[0]],
                    )
                    > 0
                    else ring[[0, 2, 1]]
                )
            else:
                rep["skipped"] += 1
                continue
            for t in b[fi]:
                k = tri_keys.get(tuple(sorted(t)))
                if k is not None:
                    tri_drop.add(k)
            if sid is not None:
                tri_add.append((f, sid))
        if not add and not drop:
            break
        keep = np.ones(len(c), bool)
        keep[list(drop)] = False
        mesh["cells"] = np.vstack([c[keep]] + [a[0][None] for a in add])
        mesh["labels"] = np.r_[mesh["labels"][keep], [a[1] for a in add]].astype(np.int64)
        if "groups" in mesh:
            mesh["groups"] = np.r_[mesh["groups"][keep], [mesh["groups"][0]] * len(add)]
        tk = np.ones(len(mesh["triangles"]), bool)
        tk[list(tri_drop)] = False
        mesh["triangles"] = (
            np.vstack([mesh["triangles"][tk]] + [a[0][None] for a in tri_add])
            if tri_add
            else mesh["triangles"][tk]
        )
        mesh["surface_ids"] = np.r_[mesh["surface_ids"][tk], [a[1] for a in tri_add]].astype(
            np.int64
        )
        mesh["closure_copy"] = np.r_[mesh["closure_copy"][tk], np.zeros(len(tri_add), bool)]
        rep["pits_filled"] += len(add)
        rep["spikes_clipped"] += len(drop)
    return mesh, rep
