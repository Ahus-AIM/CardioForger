"""One-time input preparation; simulation tensors remain on their device."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cardioforger.core.settings_tree import read_settings, settings_fingerprint


@dataclass
class MechanicalCase:
    nodes: torch.Tensor
    cells: torch.Tensor
    gradient: torch.Tensor
    volume: torch.Tensor
    basis: torch.Tensor
    parameters: torch.Tensor
    fixed: torch.Tensor
    surfaces: dict[int, torch.Tensor]
    metadata: dict
    initial_position: torch.Tensor | None = None
    original_nodes: torch.Tensor | None = None
    original_basis: torch.Tensor | None = None
    original_gradient: torch.Tensor | None = None
    original_volume: torch.Tensor | None = None
    sac_field: tuple | None = None  # (phi, origin_m, spacing_m) of a fixed sac, if prepared


def _constitutive_metadata():
    return {
        "constitutive_mode": "energy",
        "neo_hooke_isochoric_exponent": -1.0 / 3.0,
        "neo_hooke_exponent_variable": "det(C); equivalently twice this exponent on J",
        "constitutive_mode_scope": (
            "Neo-Hookean stress only; no guarantee that the assembled system is "
            "symmetric or positive definite"
        ),
        "neo_hooke_provenance": ("Energy-derived stress from a/2*(J^(-2/3)*tr(C)-3)+k/2*(J-1)^2"),
    }


def prepare_case(settings: Path, output: Path):
    """Parse the same TetGen and material inputs as upstream, without rescaling anatomy."""
    constitutive = _constitutive_metadata()
    root = read_settings(settings)
    mesh = root.find("Mesh/Tetgen")
    paths = {
        name: (settings.parent / mesh.findtext(name)).resolve()
        for name in ("Nodes", "Elements", "Bases", "Surfaces")
    }
    nodes = np.loadtxt(paths["Nodes"], skiprows=1)
    elements = np.loadtxt(paths["Elements"], skiprows=1, dtype=np.int64)
    bases = np.loadtxt(paths["Bases"], skiprows=1)[:, 1:].reshape(-1, 3, 3).transpose(0, 2, 1)
    surfaces = np.loadtxt(paths["Surfaces"], skiprows=1, dtype=np.int64)
    assert np.array_equal(nodes[:, 0], np.arange(1, len(nodes) + 1))
    assert np.array_equal(elements[:, 0], np.arange(1, len(elements) + 1))
    xyz = nodes[:, 1:4] * float(mesh.findtext("Unit"))
    cells = elements[:, 1:5] - 1
    # The upstream loader uses Gram-Schmidt in fiber, sheet, normal order.
    for j in range(3):
        for k in range(j):
            bases[:, :, j] -= (bases[:, :, j] * bases[:, :, k]).sum(1)[:, None] * bases[:, :, k]
        bases[:, :, j] /= np.linalg.norm(bases[:, :, j], axis=1)[:, None]
    bases[np.linalg.det(bases) < 0, :, 2] *= -1
    original_nodes = xyz.copy()
    original_basis = bases.copy()
    original_edges = (xyz[cells[:, 1:]] - xyz[cells[:, :1]]).transpose(0, 2, 1)
    original_inverse = np.linalg.inv(original_edges)
    original_gradient = np.concatenate(
        (-original_inverse.sum(1)[:, None], original_inverse), axis=1
    )
    original_volume = np.abs(np.linalg.det(original_edges)) / 6
    initial_position = xyz.copy()
    preload = root.findtext("Solver/Plugins/LoadUnloadedState", "false").lower() == "true"
    if preload:
        for key in ("unloadedNodes", "inflatedNodes"):
            paths[key] = (
                settings.parent / root.findtext(f"Plugins/LoadUnloadedState/{key}")
            ).resolve()
        unit = float(mesh.findtext("Unit"))  # the same unit as the mesh nodes
        unloaded = np.loadtxt(paths["unloadedNodes"], skiprows=1)[:, 1:4] * unit
        initial_position = np.loadtxt(paths["inflatedNodes"], skiprows=1)[:, 1:4] * unit
        old_edges = (xyz[cells[:, 1:]] - xyz[cells[:, :1]]).transpose(0, 2, 1)
        new_edges = (unloaded[cells[:, 1:]] - unloaded[cells[:, :1]]).transpose(0, 2, 1)
        deformation = new_edges @ np.linalg.inv(old_edges)
        local_f = bases.transpose(0, 2, 1) @ deformation @ np.linalg.inv(bases).transpose(0, 2, 1)
        # Match CBSolver::RelaxElementsAndBases, including its local-F convention
        # and sheet magnitude after orthogonalization (not renormalized upstream).
        moved = local_f @ bases
        fiber = moved[:, :, 0]
        fiber /= np.linalg.norm(fiber, axis=1)[:, None]
        sheet = moved[:, :, 1]
        sheet /= np.linalg.norm(sheet, axis=1)[:, None]
        sheet -= (fiber * sheet).sum(1)[:, None] * fiber
        bases = np.stack((fiber, sheet, np.cross(fiber, sheet)), axis=-1)
        xyz = unloaded
    edges = (xyz[cells[:, 1:]] - xyz[cells[:, :1]]).transpose(0, 2, 1)
    inv = np.linalg.inv(edges)
    gradients = np.concatenate((-inv.sum(1)[:, None], inv), axis=1)
    volume = np.abs(np.linalg.det(edges)) / 6
    material = root.find("Materials")
    default = material.find("Mat_Default")
    params = np.zeros((len(cells), 12), dtype=np.float64)
    for label in np.unique(elements[:, 5]):
        m = material.find(f"Mat_{label}")
        if m is None:
            raise ValueError(f"The settings have no Mat_{label} for the elements labelled {label}")

        def value(key, fallback=None, m=m, label=label):
            text = m.findtext(key)
            if text is None and default is not None:
                text = default.findtext(key)
            if text is None and fallback is None:
                raise ValueError(f"Mat_{label} (and Mat_Default) have no {key}")
            return float(text) if text is not None else fallback

        mask = elements[:, 5] == label
        p = params[mask]
        p[:, 0] = m.findtext("Type") == "Usyk"
        kind = "Usyk" if p[0, 0] else "NeoHooke"
        p[:, 1] = value(kind + "/a") * value(kind + "/aScale", 1.0)
        p[:, 2] = value(kind + "/k")
        if kind == "Usyk":
            p[:, 3:9] = [
                value("Usyk/" + key) * value("Usyk/bScale", 1.0)
                for key in ("bff", "bss", "bnn", "bfs", "bfn", "bns")
            ]
        p[:, 9] = value("Density", 1082)
        p[:, 10] = label
        p[:, 11] = constitutive["neo_hooke_isochoric_exponent"]
        params[mask] = p
    metadata = {
        "settings_sha256": settings_fingerprint(settings),
        "source_sha256": {
            key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()
        },
        "units": "metres, seconds, pascals, kilograms",
        **constitutive,
        "loaded_unloaded_state": preload,
        "basis_relaxation": "Upstream local-F and unnormalized orthogonalized sheet",
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez(
        output / "case.npz",
        nodes=xyz,
        original_nodes=original_nodes,
        original_basis=original_basis,
        original_gradient=original_gradient,
        original_volume=original_volume,
        initial_position=initial_position,
        cells=cells,
        gradient=gradients,
        volume=volume,
        basis=bases,
        parameters=params,
        fixed=(nodes[:, 4:5].astype(int) & np.array([1, 2, 4])) != 0,
        triangles=surfaces[:, 1:4] - 1,
        surface_ids=surfaces[:, -1],
    )
    (output / "case.json").write_text(json.dumps(metadata, indent=2))


def load_case(path, device="cuda:0"):
    path = Path(path)
    metadata = json.loads((path / "case.json").read_text())
    constitutive = _constitutive_metadata()
    metadata.update(constitutive)
    with np.load(path / "case.npz") as data:
        tensors = {
            key: torch.as_tensor(data[key], device=device)
            for key in ("nodes", "cells", "gradient", "volume", "basis", "parameters", "fixed")
        }
        # NPZ members are decoded on every __getitem__. Read these two arrays
        # once, rather than re-reading all triangles/labels for every surface.
        triangles, surface_ids = data["triangles"], data["surface_ids"]
        surfaces = {
            int(label): torch.as_tensor(triangles[surface_ids == label], device=device)
            for label in np.unique(surface_ids)
        }
        initial_position = torch.as_tensor(
            data["initial_position"] if "initial_position" in data else data["nodes"], device=device
        )
        originals = {
            key: torch.as_tensor(data[key], device=device) if key in data else None
            for key in ("original_nodes", "original_basis", "original_gradient", "original_volume")
        }
    # An explicit runtime selection changes only the Neo-Hookean law; all
    # geometry/material inputs and the source files remain unchanged.
    tensors["parameters"][:, 11] = constitutive["neo_hooke_isochoric_exponent"]
    sac_field = None
    if (path / "sac_field.npz").exists():
        with np.load(path / "sac_field.npz") as f:
            sac_field = (
                f["phi"],
                f["origin_m"],
                float(np.asarray(f["spacing_m"]).reshape(-1)[0]),
            )
    return MechanicalCase(
        sac_field=sac_field,
        **tensors,
        surfaces=surfaces,
        metadata=metadata,
        initial_position=initial_position,
        **originals,
    )
