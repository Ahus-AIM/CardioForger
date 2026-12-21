"""Deformation-dependent Karlsruhe FULL mechanoelectric feedback.

The CUDA assembly preserves the upstream local deformation/basis convention.
Full pullback is evaluated with its algebraically equivalent form
J sum_k d_k (q_k outer q_k) / |F q_k|^2. Only preparation reads host arrays.
"""

import json
import re
from pathlib import Path

import numpy as np
import torch

from cardioforger.core.hashing import file_sha256


def read_conductivity(path):
    """Read zero-frequency Kappa, anisotropy, and #material inheritance."""
    definitions = {}
    current = None
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        match = re.match(r"\[.*?\s+(\d+)\s+\d+\]", line)
        if match:
            current = int(match[1])
            definitions[current] = {"anisotropy": np.ones(3), "kappa": None}
        elif current is not None and re.fullmatch(r"#\d+", line):
            parent = definitions[int(line[1:])]
            definitions[current] = {
                "anisotropy": parent["anisotropy"].copy(),
                "kappa": parent["kappa"],
            }
        elif current is not None:
            fields = line.split()
            if fields and fields[0] == "Kappa":
                if float(fields[1]) != 0:
                    raise ValueError(
                        "Only the actual case's zero-frequency conductivity is supported"
                    )
                definitions[current]["kappa"] = float(fields[2])
            elif fields and fields[0] in ("AnisotropyX", "AnisotropyY", "AnisotropyZ"):
                definitions[current]["anisotropy"]["XYZ".index(fields[0][-1])] = float(fields[1])
    result = np.full((256, 3), np.nan)
    for material, properties in definitions.items():
        if properties["kappa"] is None:
            raise ValueError(f"Missing conductivity for material {material}")
        # Upstream explicitly stores Kappa and anisotropy in float arrays, then
        # multiplies those floats before converting the product to double.
        result[material] = (
            np.float32(properties["kappa"]) * properties["anisotropy"].astype(np.float32)
        ).astype(np.float64)
    return result


def prepare_feedback(ep_mesh, material_file, output):
    """Save exact original tetrahedra, bases, and material conductivities."""
    import meshio

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mesh = meshio.read(ep_mesh)
    if len(mesh.cells) != 1 or mesh.cells[0].type != "tetra":
        raise ValueError("Feedback requires the original linear tetrahedral EP mesh")
    cells = mesh.cells[0].data.astype(np.int32)
    basis = np.stack(
        [mesh.cell_data[name][0] for name in ("Fiber", "Sheet", "Sheetnormal")], axis=-1
    )
    materials = mesh.cell_data["Material"][0].astype(np.int32)
    conductivity = read_conductivity(material_file)
    if not np.isfinite(conductivity[np.unique(materials)]).all():
        raise ValueError("Missing material conductivity")
    for name, values in (
        ("cells", cells),
        ("basis", basis),
        ("materials", materials),
        ("conductivity", conductivity),
    ):
        np.save(output / f"{name}.npy", values)
    metadata = {
        "elements": len(cells),
        "source_mesh_sha256": file_sha256(ep_mesh),
        "material_file_sha256": file_sha256(material_file),
        "mode": "FULL",
        "basis_convention": "CBacCELLerate Prepare and CalcDeformationTensor",
        "invalid_deformation": "upstream identity-F/J=1 fallback; exposed in invalid_elements",
    }
    (output / "feedback.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


class DeformationFeedback:
    """Reassemble on the fixed CSR graph with no host matrix or scalar copies.

    ``reference_points`` and ``update`` coordinates are metres. The reference
    must be EP coordinates mapped from the unloaded mechanics configuration.
    Supply the source mechanical fiber stretch mapped to EP nodes separately.
    Original invalid-deformation fallback remains visible on the device.
    """

    def __init__(self, electrophysiology, prepared, reference_points):
        self.ep = electrophysiology
        self.device = electrophysiology.device
        self.cp = electrophysiology.cp
        root = Path(prepared)
        self.metadata = json.loads((root / "feedback.json").read_text())
        self.cells = torch.as_tensor(np.load(root / "cells.npy"), device=self.device)
        self.materials = torch.as_tensor(np.load(root / "materials.npy"), device=self.device)
        self.conductivity = torch.as_tensor(np.load(root / "conductivity.npy"), device=self.device)
        self.count = len(self.cells)
        self.data = torch.empty((self.count, 22), dtype=torch.float64, device=self.device)
        self.invalid_elements = torch.empty(self.count, dtype=torch.int32, device=self.device)
        self.reference_invalid_elements = torch.empty_like(self.invalid_elements)
        self.stiffness = torch.zeros_like(self.ep.mass_values)
        self.mass = torch.zeros_like(self.ep.mass_values)
        self.reference_points = reference_points
        self._check_points(reference_points)
        with self.ep._stream():
            self.module = self.cp.RawModule(
                code=Path(__file__).with_name("feedback.cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
            self.prepare_kernel = self.module.get_function("prepare_feedback")
            self.assemble_kernel = self.module.get_function("assemble_feedback")
            original_basis = torch.as_tensor(np.load(root / "basis.npy"), device=self.device)
            self._call(
                self.prepare_kernel,
                self.cells,
                self.ep.points * 0.001,
                reference_points,
                original_basis,
                self.data,
                self.reference_invalid_elements,
            )
        self._mass_initialized = False

    def _check_points(self, points):
        if (
            points.shape != (self.ep.count, 3)
            or points.dtype != torch.float64
            or points.device != self.device
            or not points.is_contiguous()
        ):
            raise ValueError(
                "Feedback coordinates require contiguous float64 EP-node positions on the same GPU"
            )

    def _call(self, kernel, *tensors):
        args = (
            np.int32(self.count),
            *(self.cp.from_dlpack(t) if isinstance(t, torch.Tensor) else t for t in tensors),
        )
        kernel(((self.count + 127) // 128,), (128,), args)

    def update(self, current_points, stretch=None):
        self._check_points(current_points)
        if stretch is not None:
            if (
                stretch.shape != self.ep.stretch.shape
                or stretch.device != self.device
                or stretch.dtype != torch.float64
            ):
                raise ValueError("Stretch must match the EP node vector on the same GPU")
            self.ep.stretch.copy_(stretch)
        self.stiffness.zero_()
        with self.ep._stream():
            mass_arg = (
                self.cp.from_dlpack(self.mass) if not self._mass_initialized else np.uint64(0)
            )
            self._call(
                self.assemble_kernel,
                self.cells,
                current_points,
                self.data,
                self.conductivity,
                self.materials,
                self.ep.left.indptr,
                self.ep.left.indices,
                self.stiffness,
                mass_arg,
                self.invalid_elements,
            )
            self.ep.replace_operators(self.stiffness, self.mass)
        self._mass_initialized = True
        return self.ep


class MechanicalFeedback:
    """Reverse barycentric mechanical positions/stretch, then rebuild FULL K.

    Unmapped EP nodes retain their original coordinates, as in UpdateNodes;
    their ionic stretch is zero, as in UpdateStretch's VecSet(0). Mapping
    ownership retains the explicit serial/MPI tie limitation in its metadata.
    """

    def __init__(self, heart, prepared):
        self.heart = heart
        ep, mapping = heart.electrical, heart.mapping
        if mapping.reverse_mapped is None:
            raise ValueError("FULL feedback requires a prepared reverse barycentric mapping")
        self.original_positions = (ep.points * 0.001).contiguous()
        reference = self.positions(heart.case.nodes)
        self.assembler = DeformationFeedback(ep, prepared, reference)
        self.metadata = {
            **self.assembler.metadata,
            "reverse_mapping": mapping.metadata,
            "stretch": "source T4 local-F fiber-column norm, constant at quadrature points",
            "reference": "EP nodes mapped from unloaded mechanics reference positions",
        }

    def positions(self, mechanical_positions):
        mapping = self.heart.mapping
        mapped = mapping.positions(mechanical_positions)
        return torch.where(mapping.reverse_mapped[:, None], mapped, self.original_positions)

    def update(self, electrical, mechanical_positions):
        if electrical is not self.heart.electrical:
            raise ValueError("Feedback is bound to the heart's electrical population")
        stretch = self.heart.mapping.stretch(self.heart.stretch(mechanical_positions))
        return self.assembler.update(self.positions(mechanical_positions), stretch)
