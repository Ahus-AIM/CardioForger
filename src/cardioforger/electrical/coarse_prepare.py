"""Prepare a coarse experimental EP mesh nested in the coupled mechanics mesh.

Each coupled mechanical T4 is split once into eight children, separately for the
insulated ventricular and atrial families. Every child is an affine image inside
one mechanical element, so mapped motion cannot invert it unless that parent
inverts. Fine-mesh fields are sampled, never averaged: cell material and fiber
basis from the nearest fine element centroid, nodal ionic labels and electrical
state sources from the nearest fine node, both within the same family. The
output uses the unchanged prepared-EP, feedback, mapping and ECG schemas, so the
production solver code paths run unchanged. Only preparation touches the host.
"""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from scipy import sparse

from cardioforger.core.hashing import file_sha256
from cardioforger.coupling.feedback import prepare_feedback, read_conductivity
from cardioforger.electrical.ep_prepare import CELL_MODELS

FAMILIES = {
    "ventricle": {"mechanical": (30, 31), "electrical": (1, 2, 3, 34, 35)},
    "atrium": {"mechanical": (32, 33), "electrical": (32, 33, *range(72, 81))},
}
EDGES = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
# Children in local vertex/midpoint numbering: 0-3 vertices, 4+edge midpoints.
CORNERS = np.array([(0, 4, 5, 6), (4, 1, 7, 8), (5, 7, 2, 9), (6, 8, 9, 3)])
# Octahedron diagonal and its surrounding midpoint ring for each split choice.
OCTAHEDRA = (
    (4, 9, (5, 6, 8, 7)),
    (5, 8, (4, 7, 9, 6)),
    (6, 7, (4, 5, 9, 8)),
)


def signed_volumes(points, cells):
    edges = points[cells[:, 1:]] - points[cells[:, :1]]
    return np.linalg.det(edges) / 6


def refine_tetrahedra(points, cells):
    """Red-refine T4 cells; the octahedron uses its shortest diagonal.

    Returns positively oriented children, their parent index and whether each
    child touches the parent centroid (the four octahedron-diagonal children).
    """
    points = np.asarray(points, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.int64)
    if (signed_volumes(points, cells) <= 0).any():
        raise ValueError("Parent tetrahedra must be positively oriented")
    pairs = np.sort(cells[:, EDGES], axis=2).reshape(-1, 2)
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    nodes = np.vstack((points, points[unique].mean(1)))
    local = np.hstack((cells, len(points) + inverse.reshape(-1, 6)))
    diagonals = np.stack(
        [np.linalg.norm(nodes[local[:, a]] - nodes[local[:, b]], axis=1) for a, b, _ in OCTAHEDRA],
        axis=1,
    ).argmin(1)
    children = [local[:, corner] for corner in CORNERS]
    inner = []
    for choice, (a, b, ring) in enumerate(OCTAHEDRA):
        rows = np.flatnonzero(diagonals == choice)
        for k in range(4):
            selected = (a, b, ring[k], ring[(k + 1) % 4])
            inner.append((rows, local[rows][:, selected]))
    parent = np.concatenate([np.arange(len(cells))] * 4 + [rows for rows, _ in inner])
    result = np.vstack(children + [values for _, values in inner])
    central = np.r_[np.zeros(4 * len(cells), bool), np.ones(len(result) - 4 * len(cells), bool)]
    negative = signed_volumes(nodes, result) < 0
    result[negative] = result[negative][:, [0, 1, 3, 2]]
    order = np.lexsort((~central, parent))
    return nodes, result[order], parent[order], central[order]


def assemble_operators(points_mm, cells, basis, materials, conductivity):
    """Consistent T4 mass and FULL-feedback stiffness at identity deformation.

    Identical formula to ``feedback.cu`` with reference=current=original EP
    coordinates: K_e = V sum_k sigma_k (g.q_k)(g.q_k)^T / |q_k|^2, with the
    upstream normalize-before-project basis convention, and M_e = V(1+I)/20.
    """
    x = np.asarray(points_mm, dtype=np.float64) * 0.001
    cells = np.asarray(cells, dtype=np.int64)
    edges = (x[cells[:, 1:]] - x[cells[:, :1]]).transpose(0, 2, 1)
    volume = np.linalg.det(edges) / 6
    if (volume <= 0).any() or not np.isfinite(volume).all():
        raise ValueError("Coarse EP tetrahedra must be finite and positively oriented")
    inverse = np.linalg.inv(edges)
    gradient = np.concatenate((-inverse.sum(1, keepdims=True), inverse), axis=1)
    q = np.asarray(basis, dtype=np.float64).copy()
    for col in range(3):
        q[:, :, col] /= np.linalg.norm(q[:, :, col], axis=1)[:, None]
        for earlier in range(col):
            dot = (q[:, :, col] * q[:, :, earlier]).sum(1)
            q[:, :, col] -= dot[:, None] * q[:, :, earlier]
    sigma = conductivity[materials] / (q**2).sum(1)
    projection = np.einsum("eir,erk->eik", gradient, q)
    local = np.einsum("e,eik,ek,ejk->eij", volume, projection, sigma, projection)
    rows = np.repeat(cells, 4, axis=1).ravel()
    cols = np.tile(cells, (1, 4)).ravel()
    mass_local = volume[:, None, None] * (np.eye(4) + 1) / 20
    shape = (len(x), len(x))

    def build(values):
        matrix = sparse.csr_matrix((values.ravel(), (rows, cols)), shape=shape)
        matrix.sum_duplicates()
        matrix.sort_indices()
        return matrix

    stiffness, mass = build(local), build(mass_local)
    if not (
        np.array_equal(stiffness.indptr, mass.indptr)
        and np.array_equal(stiffness.indices, mass.indices)
    ):
        raise ValueError("Mass/stiffness CSR topology mismatch")
    return mass, stiffness


def _family_of(labels, family):
    return np.isin(labels, FAMILIES[family]["electrical"])


def map_stimulation(stimulation, fine_points, fine_source, coarse_points, coarse_family, labels):
    """Keep every fine stimulus cluster: coarse nodes sourced from a stimulated
    fine node, plus the nearest same-family coarse node of every stimulated node."""
    from scipy.spatial import cKDTree

    rows = {}
    by_node = {int(row[0]): row[1:] for row in stimulation}
    for node, row in enumerate(fine_source):
        if int(row) in by_node:
            rows[node] = by_node[int(row)]
    for family in FAMILIES:
        coarse = np.flatnonzero(coarse_family == family)
        fine = stimulation[_family_of(labels[stimulation[:, 0].astype(int)], family)]
        if not len(fine):
            continue
        _, nearest = cKDTree(coarse_points[coarse]).query(fine_points[fine[:, 0].astype(int)])
        for node, row in zip(coarse[nearest], fine[:, 1:], strict=True):
            if int(node) in rows and not np.array_equal(rows[int(node)], row):
                raise ValueError("Coarse stimulus node receives conflicting schedules")
            rows[int(node)] = row
    nodes = np.array(sorted(rows), dtype=np.float64)
    return np.column_stack((nodes, np.array([rows[int(n)] for n in nodes])))


def build_coarse_mesh(case_npz, fine_vtu, fine_prepared):
    """Return the nested coarse mesh and its sampled fine-mesh fields."""
    import meshio
    from scipy.spatial import cKDTree

    with np.load(case_npz) as case:
        mechanical_points = np.asarray(case["original_nodes"], dtype=np.float64) * 1000
        mechanical_cells = case["cells"].astype(np.int64)
        mechanical_materials = case["parameters"][:, 10].astype(np.int64)
    fine = meshio.read(fine_vtu)
    fine_points = np.asarray(fine.points, dtype=np.float64)
    fine_cells = fine.get_cells_type("tetra")
    fine_cell_material = fine.cell_data_dict["Material"]["tetra"].astype(np.int64)
    fine_basis = np.stack(
        [fine.cell_data_dict[name]["tetra"] for name in ("Fiber", "Sheet", "Sheetnormal")], -1
    )
    labels = np.load(Path(fine_prepared) / "material.npy")
    fine_centroids = fine_points[fine_cells].mean(1)
    parts, offset = [], 0
    for family, ids in FAMILIES.items():
        parents = np.flatnonzero(np.isin(mechanical_materials, ids["mechanical"]))
        used, local = np.unique(mechanical_cells[parents], return_inverse=True)
        nodes, children, parent, central = refine_tetrahedra(
            mechanical_points[used], local.reshape(-1, 4)
        )
        centroids = nodes[children].mean(1)
        # The four children sharing the parent centroid take the material at that
        # centroid, so the containing forward map stays unambiguous.
        parent_centroids = mechanical_points[mechanical_cells[parents[parent[central]]]].mean(1)
        candidates = np.flatnonzero(np.isin(fine_cell_material, ids["electrical"]))
        tree = cKDTree(fine_centroids[candidates])
        element = candidates[tree.query(centroids)[1]]
        material = fine_cell_material[element]
        material[central] = fine_cell_material[candidates[tree.query(parent_centroids)[1]]]
        fine_nodes = np.flatnonzero(_family_of(labels, family))
        distance, nearest = cKDTree(fine_points[fine_nodes]).query(nodes)
        parts.append(
            dict(
                family=family,
                points=nodes,
                cells=children + offset,
                parent=parents[parent],
                material=material,
                basis=fine_basis[element],
                source=fine_nodes[nearest],
                source_distance=distance,
            )
        )
        offset += len(nodes)
    mesh = {
        key: np.concatenate([part[key] for part in parts])
        for key in ("points", "cells", "parent", "material", "basis", "source", "source_distance")
    }
    mesh["family"] = np.concatenate([np.full(len(p["points"]), p["family"]) for p in parts])
    mesh["labels"] = labels[mesh["source"]]
    mesh["fine_points"] = fine_points
    mesh["fine_labels"] = labels
    return mesh


def scaled_conductivity(material_file, scales):
    conductivity = read_conductivity(material_file)
    for material, factor in scales.items():
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("Conductivity scale factors must be finite and positive")
        conductivity[int(material)] *= factor
    return conductivity


def prepare_coarse_electrical(
    case_root,
    fine_vtu,
    fine_prepared,
    material_file,
    output,
    *,
    conductivity_scale=None,
):
    """Write prepared EP, feedback inputs, coarse EP.vtu and the fine-node transfer."""
    import meshio

    output, fine_prepared = Path(output), Path(fine_prepared)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new coarse electrical output directory")
    scales = {int(k): float(v) for k, v in (conductivity_scale or {}).items()}
    case_npz = Path(case_root) / "case.npz"
    mesh = build_coarse_mesh(case_npz, fine_vtu, fine_prepared)
    stimulation = map_stimulation(
        np.load(fine_prepared / "stimulation.npy"),
        mesh["fine_points"],
        mesh["source"],
        mesh["points"],
        mesh["family"],
        mesh["fine_labels"],
    )
    conductivity = scaled_conductivity(material_file, scales)
    mass, stiffness = assemble_operators(
        mesh["points"], mesh["cells"], mesh["basis"], mesh["material"], conductivity
    )
    output.mkdir(parents=True, exist_ok=True)
    vtu = output / "EP.vtu"
    meshio.write(
        vtu,
        meshio.Mesh(
            mesh["points"],
            [("tetra", mesh["cells"].astype(np.int64))],
            cell_data={
                "Material": [mesh["material"].astype(np.float64)],
                "Fiber": [mesh["basis"][:, :, 0]],
                "Sheet": [mesh["basis"][:, :, 1]],
                "Sheetnormal": [mesh["basis"][:, :, 2]],
            },
        ),
        binary=True,
        compression="zlib",
    )
    sparse.save_npz(output / "stiffness.npz", stiffness, compressed=False)
    sparse.save_npz(output / "mass.npz", mass, compressed=False)
    np.save(output / "material.npy", mesh["labels"].astype(np.int32))
    np.save(output / "stimulation.npy", stimulation)
    np.save(output / "points.npy", mesh["points"])
    np.savez(
        output / "transfer.npz",
        fine_node=mesh["source"],
        fine_distance_mm=mesh["source_distance"],
        parent_mechanical_element=mesh["parent"],
        fine_points_sha256=np.array(
            hashlib.sha256(np.ascontiguousarray(mesh["fine_points"]).tobytes()).hexdigest()
        ),
    )
    fine_manifest = json.loads((fine_prepared / "manifest.json").read_text())
    for name, _ in sorted(set(CELL_MODELS.values())):
        shutil.copyfile(fine_prepared / f"{name}.bin", output / f"{name}.bin")
        if (fine_prepared / f"{name}.json").exists():
            shutil.copyfile(fine_prepared / f"{name}.json", output / f"{name}.json")
    feedback = output / "feedback"
    prepare_feedback(vtu, material_file, feedback)
    np.save(feedback / "conductivity.npy", conductivity)
    feedback_metadata = json.loads((feedback / "feedback.json").read_text())
    feedback_metadata["conductivity_scale"] = {str(k): v for k, v in sorted(scales.items())}
    (feedback / "feedback.json").write_text(json.dumps(feedback_metadata, indent=2) + "\n")
    family_counts = {
        family: {
            "nodes": int((mesh["family"] == family).sum()),
            "fine_nodes": int(_family_of(mesh["fine_labels"], family).sum()),
        }
        for family in FAMILIES
    }
    manifest = {
        **{
            key: fine_manifest[key]
            for key in (
                "source_revision",
                "dt_seconds",
                "theta",
                "surface_to_volume",
                "membrane_capacitance",
                "splitting",
                "cell_fixtures",
            )
        },
        "nodes": len(mesh["points"]),
        "nnz": int(stiffness.nnz),
        "coordinates": "mechanical original_nodes x1000 and edge midpoints, millimetres",
        "feedback": "initial operators use the FULL feedback formula at identity deformation",
        "sources": {
            "case.npz": file_sha256(case_npz),
            "fine EP.vtu": file_sha256(fine_vtu),
            "fine material.npy": file_sha256(fine_prepared / "material.npy"),
            "fine stimulation.npy": file_sha256(fine_prepared / "stimulation.npy"),
            "materialIntra.def": file_sha256(material_file),
        },
        "coarse_model": {
            "status": "experimental screening model; not a qualified substitute",
            "method": "one red refinement of coupled mechanical T4 per insulated family",
            "elements": len(mesh["cells"]),
            "fine_nodes": len(mesh["fine_labels"]),
            "families": family_counts,
            "cell_fields": "nearest same-family fine centroid; centroid-sharing children use "
            "the parent-centroid material",
            "nodal_labels": "nearest same-family fine node (transfer.npz fine_node)",
            "stimulus_nodes": len(stimulation),
            "stimulus_policy": "nodes sourced from stimulated fine nodes plus nearest coarse "
            "node per stimulated fine node; amplitudes/schedules unchanged",
            "conductivity_scale": {str(k): v for k, v in sorted(scales.items())},
            "maximum_label_source_distance_mm": float(mesh["source_distance"].max()),
            "checkpoints": "fresh identity; fine states enter only via transfer-electrical-state",
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
