"""Read the original assembled PETSc monodomain operators without PETSc.

Only preprocessing touches host arrays. Native binary matrices are preserved;
no graph Laplacian, artificial anatomy, or recomputed conductivity is used.
"""

import json
import shutil
from pathlib import Path

import numpy as np
from scipy import sparse

from cardioforger.core.hashing import file_sha256
from cardioforger.electrical.ionic import CellData

CELL_MODELS = {
    1: ("ohara_endo", "ohara"),
    2: ("ohara_mid", "ohara"),
    3: ("ohara_epi", "ohara"),
    32: ("CourtemancheEtAl", "courtemanche"),
    33: ("CourtemancheEtAl", "courtemanche"),
    34: ("ohara_mid", "ohara"),
    35: ("ohara_mid", "ohara"),
    72: ("CourtemancheEtAl_CT", "courtemanche"),
    **{k: ("CourtemancheEtAl", "courtemanche") for k in (73, 74, 75, 76, 77, 78, 80)},
    79: ("CourtemancheEtAl_APG", "courtemanche"),
}
DUMMY_MATERIALS = {0, 68, 71}


def read_petsc_matrix(path):
    with open(path, "rb") as handle:
        header = np.fromfile(handle, dtype=">i4", count=4)
        if len(header) != 4 or header[0] != 1211216:
            raise ValueError("Expected real, 32-bit-index PETSc binary matrix")
        _, rows, cols, nnz = map(int, header)
        counts = np.fromfile(handle, dtype=">i4", count=rows).astype(np.int32)
        indices = np.fromfile(handle, dtype=">i4", count=nnz).astype(np.int32)
        values = np.fromfile(handle, dtype=">f8", count=nnz).astype(np.float64)
        if len(values) != nnz or handle.read(1) or int(counts.sum()) != nnz:
            raise ValueError("Truncated or unsupported PETSc matrix")
    indptr = np.r_[np.int32(0), np.cumsum(counts, dtype=np.int32)]
    matrix = sparse.csr_matrix((values, indices, indptr), shape=(rows, cols))
    if not np.isfinite(values).all() or rows != cols:
        raise ValueError("Nonfinite or nonsquare monodomain matrix")
    return matrix


def read_petsc_vector(path):
    with open(path, "rb") as handle:
        header = np.fromfile(handle, dtype=">i4", count=2)
        if len(header) != 2 or header[0] != 1211214:
            raise ValueError("Expected real PETSc binary vector")
        values = np.fromfile(handle, dtype=">f8", count=int(header[1])).astype(np.float64)
        if len(values) != header[1] or handle.read(1):
            raise ValueError("Truncated or unsupported PETSc vector")
    return values


def prepare_electrophysiology(case_root, cell_fixtures, output):
    """Prepare the pinned JPhys case operators and six C++ cell parameter sets."""
    root, fixtures, output = map(Path, (case_root, cell_fixtures, output))
    for name, model in sorted(set(CELL_MODELS.values())):
        if CellData.load(fixtures / f"{name}.bin", model).metadata["dt_seconds"] != 1e-5:
            raise ValueError(
                "Native preparation requires 10us ionic fixtures; use the explicit runtime "
                "study timestep and matching cell_fixtures for other timesteps"
            )
    output.mkdir(parents=True, exist_ok=True)
    stiffness = read_petsc_matrix(root / "geoFiles/heart.mat")
    mass = read_petsc_matrix(root / "geoFiles/heart.mass.mat")
    material = read_petsc_vector(root / "geoFiles/heart.vec")
    if stiffness.shape != mass.shape or len(material) != mass.shape[0]:
        raise ValueError("EP matrix and material dimensions disagree")
    if not np.equal(material, material.astype(np.int32)).all():
        raise ValueError("Nonintegral material IDs")
    unknown = set(material.astype(int)) - set(CELL_MODELS) - DUMMY_MATERIALS
    if unknown:
        raise ValueError(f"Unsupported actual cell material IDs: {unknown}")
    sparse.save_npz(output / "stiffness.npz", stiffness, compressed=False)
    sparse.save_npz(output / "mass.npz", mass, compressed=False)
    np.save(output / "material.npy", material.astype(np.int32))
    stimulation = np.loadtxt(root / "stimFiles/stimulation.acnd", usecols=range(5), ndmin=2)
    if ((stimulation[:, 0] < 0) | (stimulation[:, 0] >= len(material))).any():
        raise ValueError("Stimulus node index outside EP mesh")
    np.save(output / "stimulation.npy", stimulation)
    for name, _ in sorted(set(CELL_MODELS.values())):
        shutil.copyfile(fixtures / f"{name}.bin", output / f"{name}.bin")
        sidecar = fixtures / f"{name}.json"
        if sidecar.exists():
            shutil.copyfile(sidecar, output / sidecar.name)
        else:
            (output / sidecar.name).unlink(missing_ok=True)
    # Original coordinates are retained for interpolation into the mechanics mesh.
    import meshio

    mesh = meshio.read(root / "geoFiles/EP.vtu")
    if len(mesh.points) != len(material):
        raise ValueError("EP coordinates do not match assembled operator")
    np.save(output / "points.npy", mesh.points)
    manifest = {
        "source_revision": "e8858d781ce12af1fca093a81a0a06522ad738bd",
        "nodes": len(material),
        "nnz": stiffness.nnz,
        "dt_seconds": 1e-5,
        "theta": 0.5,
        "surface_to_volume": 140000.0,
        "membrane_capacitance": 0.01,
        "splitting": "Godunow reaction then theta diffusion",
        "coordinates": "original EP.vtu coordinates, millimetres",
        "feedback": (
            "fixed reference diffusion operators; "
            "deformation-dependent conductivity not implemented"
        ),
        "sources": {
            str(p.relative_to(root)): file_sha256(p)
            for p in (
                root / "geoFiles/heart.mat",
                root / "geoFiles/heart.mass.mat",
                root / "geoFiles/heart.vec",
                root / "stimFiles/stimulation.acnd",
                root / "settings/IV.aclt",
            )
        },
        "cell_fixtures": {
            f"{name}.bin": file_sha256(fixtures / f"{name}.bin")
            for name, _ in sorted(set(CELL_MODELS.values()))
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
