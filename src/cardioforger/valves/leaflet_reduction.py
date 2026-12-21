"""Immutable, geometry-specific interior bases with unchanged physical energies."""

import hashlib
from dataclasses import replace

import numpy as np

IDENTITY = "generated-vector-interior-reduced-basis-v1"
KEY = "leaflet_reduced_basis"


def interior_vertex_ids(geometry):
    result = []
    for leaflet in range(len(geometry.leaflet_names)):
        ids = np.unique(geometry.triangles[geometry.triangle_leaflet_ids == leaflet])
        radial = geometry.radial_coordinates[ids]
        result.append(ids[(radial > 0) & (radial < 1)])
    if not result or not len(result[0]) or len({len(ids) for ids in result}) != 1:
        raise ValueError("Interior basis requires equally sized nonempty leaflet interiors")
    return result


def prepare_leaflet_reduced_basis(geometry, coefficients, *, rationale, source_records):
    """Declare a NEW variational subspace, without changing reference vertices.

    Coefficients have shape (leaflet, interior vertex, local component, mode),
    where local components are annulus-normal/hinge-tangent/cross-tangent. The
    existing dimensionless radial/span factor remains in the displacement map.
    This prepares a model; it never maps or replaces accepted physical histories.
    """
    if (
        geometry.provenance.get("geometry_origin") != "generated"
        or "leaflet_bending" not in geometry.provenance
        or KEY in geometry.provenance
    ):
        raise ValueError("New generated geometric-bending basis preparation required")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("Explicit reduced-basis rationale required")
    if (
        not isinstance(source_records, list)
        or not source_records
        or not all(isinstance(record, dict) and record for record in source_records)
    ):
        raise ValueError("Explicit basis source records required")
    ids = interior_vertex_ids(geometry)
    basis = np.array(coefficients, dtype=np.float64, copy=True)
    if (
        basis.ndim != 4
        or basis.shape[:3] != (len(ids), len(ids[0]), 3)
        or not 1 <= basis.shape[3] <= min(32, len(ids[0]) * 3)
        or not np.isfinite(basis).all()
    ):
        raise ValueError("Finite dimensionless vector-interior coefficient array required")
    rank = basis.shape[3]
    if any(np.linalg.matrix_rank(matrix.reshape(-1, rank)) != rank for matrix in basis):
        raise ValueError("Every leaflet basis must have independent columns")
    provenance = dict(geometry.provenance)
    provenance[KEY] = {
        "identity": IDENTITY,
        "source_geometry_fingerprint": geometry.fingerprint(),
        "interior_vertex_ids": [values.tolist() for values in ids],
        "rank_per_leaflet": rank,
        "coefficients": basis.tolist(),
        "coefficients_sha256": hashlib.sha256(basis.tobytes()).hexdigest(),
        "coordinates": "Dimensionless mode amplitudes; existing material-column opening "
        "angles remain independent and unchanged",
        "components": "Corotated annulus-normal/hinge-tangent/cross-tangent, multiplied "
        "by the same 0.25*span*r^2*(1-r) as the full-vector reference",
        "physical_law": "Variational restriction of unchanged membrane, geometric bending, "
        "pressure, wall, coaptation and cable energies; no prescribed waveform",
        "source_records": source_records,
        "rationale": rationale,
        "limitations": "Geometry-specific experimental subspace; richer/temporal, held-out "
        "supports/material/defect and workflow qualification required. No history remapping.",
    }
    return replace(geometry, provenance=provenance)


def validated_reduced_shapes(geometry):
    """Validate identity/provenance and return material-vertex-local mode weights."""
    design = geometry.provenance.get(KEY, {})
    ids = interior_vertex_ids(geometry)
    rank = design.get("rank_per_leaflet")
    basis = np.asarray(design.get("coefficients"), dtype=np.float64)
    without_basis = dict(geometry.provenance)
    without_basis.pop(KEY, None)
    if (
        design.get("identity") != IDENTITY
        or not isinstance(rank, int)
        or not 1 <= rank <= min(32, len(ids[0]) * 3)
        or basis.shape != (len(ids), len(ids[0]), 3, rank)
        or not np.isfinite(basis).all()
        or design.get("interior_vertex_ids") != [values.tolist() for values in ids]
        or hashlib.sha256(basis.tobytes()).hexdigest() != design.get("coefficients_sha256")
        or replace(geometry, provenance=without_basis).fingerprint()
        != design.get("source_geometry_fingerprint")
    ):
        raise ValueError("Reduced basis or its exact source geometry identity differs")
    if any(np.linalg.matrix_rank(matrix.reshape(-1, rank)) != rank for matrix in basis):
        raise ValueError("Reduced basis columns are dependent")
    shapes = np.zeros((len(geometry.vertices_m), 3, rank), dtype=np.float64)
    for indices, matrix in zip(ids, basis, strict=True):
        shapes[indices] = matrix
    return shapes, rank
