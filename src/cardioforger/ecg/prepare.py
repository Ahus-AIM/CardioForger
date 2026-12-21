"""Homogeneous infinite-conductor Green recovery, linear tetrahedra, FP64 offline."""

import hashlib
import json
from pathlib import Path

import numpy as np

from cardioforger.ecg.leads import electrode_to_independent

PRIMARY_SOURCES = (
    "https://opencarp.org/documentation/examples/02_ep_tissue/07_extracellular",
    "https://opencarp.org/documentation/examples/02_ep_tissue/09_leadfield",
)


def array_hash(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(str((array.shape, array.dtype.str)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def quadrature(name):
    if name == "centroid":
        return np.full((1, 4), 0.25), np.ones(1)
    if name == "tetra4":
        a, b = (5 + 3 * np.sqrt(5)) / 20, (5 - np.sqrt(5)) / 20
        bary = np.full((4, 4), b)
        np.fill_diagonal(bary, a)
        return bary, np.full(4, 0.25)
    order = int(name.removeprefix("duffy"))
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes, weights = (nodes + 1) / 2, weights / 2
    u, v, w = np.meshgrid(nodes, nodes, nodes, indexing="ij")
    wu, wv, ww = np.meshgrid(weights, weights, weights, indexing="ij")
    x, y, z = u, (1 - u) * v, (1 - u) * (1 - v) * w
    bary = np.stack((1 - x - y - z, x, y, z), axis=-1).reshape(-1, 4)
    return bary, (6 * wu * wv * ww * (1 - u) ** 2 * (1 - v)).ravel()


def conductivity_tensors(basis, principal):
    basis = np.asarray(basis, dtype=np.float64).copy()
    for axis in range(3):
        for prior in range(axis):
            basis[:, :, axis] -= (basis[:, :, axis] * basis[:, :, prior]).sum(1)[:, None] * basis[
                :, :, prior
            ]
        norm = np.linalg.norm(basis[:, :, axis], axis=1)
        if not np.isfinite(norm).all() or (norm <= 1e-12).any():
            raise ValueError("Missing/degenerate source fiber basis")
        basis[:, :, axis] /= norm[:, None]
    return np.einsum("eik,k,ejk->eij", basis, principal, basis)


def assemble_weights(points_m, cells, sigma_i, config, *, chunk=50_000):
    """Return 8xN nodal weights; electrodes near/inside any source tet are rejected.

    Phi(r)=-integral sigma_i grad(Vm).(r-x)/|r-x|^3 /(4*pi*sigma_bath).
    No minimum-distance floor, tissue truncation or whole-heart dipole shortcut.
    """
    points = np.asarray(points_m, dtype=np.float64)
    cells = np.asarray(cells)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Finite source points in metres required")
    if cells.ndim != 2 or cells.shape[1] != 4 or not np.issubdtype(cells.dtype, np.integer):
        raise ValueError("Linear tetrahedral integer connectivity required")
    if cells.size and (cells.min() < 0 or cells.max() >= len(points)):
        raise ValueError("Source cell index outside node ordering")
    electrodes = np.asarray(config.electrodes_m)
    bary, quadrature_weights = quadrature(config.quadrature)
    lead_matrix = electrode_to_independent()
    output = np.zeros((8, len(points)), dtype=np.float64)
    for start in range(0, len(cells), chunk):
        selected = cells[start : start + chunk]
        tetra = points[selected]
        edges = (tetra[:, 1:] - tetra[:, :1]).transpose(0, 2, 1)
        determinant = np.linalg.det(edges)
        singular = np.linalg.svd(edges, compute_uv=False)
        if not np.isfinite(determinant).all() or (singular[:, -1] <= singular[:, 0] * 1e-12).any():
            raise ValueError("Invalid/degenerate source tetrahedron")
        inverse = np.linalg.inv(edges)
        gradients = np.concatenate((-inverse.sum(1)[:, None], inverse), axis=1)
        tensor = sigma_i(start, start + len(selected)) if callable(sigma_i) else np.asarray(sigma_i)
        if tensor.shape == (3, 3):
            tensor = np.broadcast_to(tensor, (len(selected), 3, 3))
        elif not callable(sigma_i):
            tensor = tensor[start : start + len(selected)]
        if (
            tensor.shape != (len(selected), 3, 3)
            or not np.isfinite(tensor).all()
            or not np.allclose(tensor, tensor.transpose(0, 2, 1))
        ):
            raise ValueError(
                "Explicit finite symmetric intracellular tensor per source element required"
            )
        if (np.linalg.eigvalsh(tensor) <= 0).any():
            raise ValueError("Intracellular conductivity must be positive definite")
        centroid = tetra.mean(1)
        radius = np.linalg.norm(tetra - centroid[:, None], axis=2).max(1)
        distances = np.linalg.norm(electrodes[:, None] - centroid[None], axis=2)
        if (distances <= config.near_radius_ratio * radius).any():
            raise ValueError(
                "Electrode inside/on/near source tetrahedron: refine geometry/quadrature explicitly"
            )
        recovery = np.zeros((9, len(selected), 3))
        for shape, weight in zip(bary, quadrature_weights, strict=True):
            point = np.einsum("a,eac->ec", shape, tetra)
            delta = electrodes[:, None] - point[None]
            recovery += weight * delta / np.linalg.norm(delta, axis=2)[..., None] ** 3
        recovery *= np.abs(determinant)[None, :, None] / (24 * np.pi * config.bath_s_per_m)
        lead_recovery = np.einsum("le,eac->lac", lead_matrix, recovery)
        gradient_sigma = gradients @ tensor
        local = -np.einsum("eac,lec->lea", gradient_sigma, lead_recovery)
        local[:, :, 0] = -local[:, :, 1:].sum(2)
        for lead in range(8):
            output[lead] += np.bincount(
                selected.ravel(), weights=local[lead].ravel(), minlength=len(points)
            )
    return output


def save_prepared(output, weights, config, *, provenance):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Prepared ECG directory must be new/empty")
    metadata = {
        "schema": 1,
        "backend": "homogeneous-unbounded-reference-geometry-v1",
        "config": config.to_dict(),
        "weights_sha256": array_hash(weights),
        "shape": list(weights.shape),
        "dtype": "float64",
        "units": "Vm volts → lead volts",
        "source_sign": "primary current=-sigma_i*grad(Vm)",
        "conductor_geometry": "fixed reference; deformation of conductor/sources omitted",
        "limitations": "No anatomical torso/blood/lungs or clinical electrode calibration",
        "primary_sources": PRIMARY_SOURCES,
        "provenance": provenance,
    }
    path = output / "weights.npy"
    with path.with_suffix(".partial").open("wb") as stream:
        np.save(stream, weights)
    path.with_suffix(".partial").replace(path)
    temporary = output / "metadata.partial.json"
    temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False))
    temporary.replace(output / "metadata.json")
    return metadata


def direct_recovery(points_m, cells, sigma_i, voltage_v, electrodes_m, bath_s_per_m, *, order=8):
    """Independent small-fixture FP64 element reference using high-order Duffy integration."""
    bary, weights = quadrature("duffy" + str(order))
    result = np.zeros(len(electrodes_m), dtype=np.float64)
    for index, cell in enumerate(cells):
        tetra = np.asarray(points_m)[cell]
        edges = tetra[1:] - tetra[0]
        gradient = np.linalg.solve(edges, np.asarray(voltage_v)[cell[1:]] - voltage_v[cell[0]])
        tensor = sigma_i if np.asarray(sigma_i).shape == (3, 3) else sigma_i[index]
        primary = -tensor @ gradient
        volume = abs(np.linalg.det(edges)) / 6
        for shape, weight in zip(bary, weights, strict=True):
            point = shape @ tetra
            for electrode, position in enumerate(electrodes_m):
                delta = position - point
                result[electrode] += (
                    volume * weight * primary.dot(delta) / np.linalg.norm(delta) ** 3
                )
    return result / (4 * np.pi * bath_s_per_m)


def prepare_real(ep_prepared, feedback_prepared, output, *, config=None, chunk=50_000):
    """Stream the real EP reference mesh; source inputs remain immutable/read-only."""
    from cardioforger.ecg.config import illustrative_config
    from cardioforger.electrical.ep_prepare import CELL_MODELS

    ep, feedback = Path(ep_prepared), Path(feedback_prepared)
    native_points = np.load(ep / "points.npy", mmap_mode="r")
    source_points = np.asarray(native_points, dtype=np.float64) * 0.001
    config = illustrative_config(source_points) if config is None else config
    rotation = np.asarray(config.source_to_body_rotation)
    points = (source_points - config.heart_origin_source_m) @ rotation.T
    cells = np.load(feedback / "cells.npy", mmap_mode="r")
    materials = np.load(feedback / "materials.npy", mmap_mode="r")
    basis = np.load(feedback / "basis.npy", mmap_mode="r")
    selected = np.flatnonzero(np.isin(materials, list(CELL_MODELS)))
    source_cells = cells[selected]

    def tensor(start, end):
        axes = np.einsum("ij,ejk->eik", rotation, basis[selected[start:end]])
        return conductivity_tensors(axes, config.intracellular_s_per_m)

    weights = assemble_weights(points, source_cells, tensor, config, chunk=chunk)
    return save_prepared(
        output,
        weights,
        config,
        provenance={
            "source_ep_prepared": str(ep.resolve()),
            "source_feedback": str(feedback.resolve()),
            "source_points_order_sha256": array_hash(source_points),
            "native_points_order_sha256": array_hash(native_points),
            "native_points_dtype": native_points.dtype.str,
            "electrical_metadata": json.loads((ep / "manifest.json").read_text()),
            "body_points_sha256": array_hash(points),
            "source_cells_sha256": array_hash(cells),
            "source_basis_sha256": array_hash(basis),
            "source_materials_sha256": array_hash(materials),
            "source_elements": len(source_cells),
            "all_elements": len(cells),
            "source_material_ids": sorted(map(int, np.unique(materials[selected]))),
            "source_coordinate_units": "EP points millimetres; multiplied by0.001 once",
            "conductivity": "explicit intracellular principal values; monodomain values unused",
            "preparation_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
